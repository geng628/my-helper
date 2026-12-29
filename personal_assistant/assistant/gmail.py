"""只读 Gmail 邮件头。私聊投递与模型、共享值班记录分离。"""
from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from email.errors import HeaderParseError
from email.header import decode_header, make_header
from email.utils import parseaddr
from pathlib import Path
from typing import Any

import httpx

from personal_assistant.assistant.channels import ChannelRegistry
from personal_assistant.assistant.events import OutboundMessage
from personal_assistant.shared.primitives import SHANGHAI_TZ, atomic_write_text, ensure_private_dir, reject_symlink

SCOPE = "https://www.googleapis.com/auth/gmail.metadata"
TOKEN_URL = "https://oauth2.googleapis.com/token"
_API = "https://gmail.googleapis.com/gmail/v1/users/me/"
_LABELS = ("INBOX", "IMPORTANT", "UNREAD")
_USAGE = "/gmail check 验证授权，/gmail on 开启，/gmail list 查看重要未读，/gmail off 关闭。"
_SETUP = "Gmail 未授权。请先运行 scripts/gmail_auth.py 完成 Google 授权。"
_MAX_ALERTS = 5
_BATCH_SIZE = 25
_SEEN_LIMIT = 1000


# 对外只显示固定诊断，避免 OAuth 或邮件接口响应进入聊天和日志
class GmailError(ValueError):
    pass


# 凭据和订阅均不可由工作区工具读取，也不跟随到其他账号
def _save(path: Path, data: dict[str, Any]) -> None:
    ensure_private_dir(path.parent)
    reject_symlink(path)
    atomic_write_text(path, json.dumps(data), mode=0o600)


# 重新授权可能换了邮箱，必须重新确认目标私聊
def save_grant(root: Path, client_id: str, client_secret: str, refresh_token: str) -> None:
    _save(root / "config/gmail.json", {
        "client_id": client_id, "client_secret": client_secret, "refresh_token": refresh_token,
        "grant": secrets.token_hex(16),
    })


# 在无配置的正常启动路径上不建文件，不沿用权限过宽的凭据
def _load(path: Path) -> dict[str, Any]:
    reject_symlink(path.parent)
    reject_symlink(path)
    if not path.exists():
        return {}
    st = path.stat()
    if not path.is_file() or st.st_nlink != 1 or (os.name == "posix" and st.st_mode & 0o077):
        raise GmailError("请检查 Gmail 配置文件类型及 0600 权限。")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise GmailError("Gmail 配置格式错误。")
    return raw


# 授权和巡检使用同一条显式代理路径，不继承系统的 SOCKS 或替换测试传输
def gmail_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    proxy = os.getenv("MY_HELPER_GMAIL_PROXY", "").strip() if transport is None else ""
    try:
        if proxy:
            url = httpx.URL(proxy)
            if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment or url.path != "/":
                raise ValueError
        return httpx.AsyncClient(base_url=_API, transport=transport, proxy=proxy or None, trust_env=False,
                                 follow_redirects=False, timeout=10)
    except (httpx.InvalidURL, ValueError):
        raise GmailError("请将 MY_HELPER_GMAIL_PROXY 设为不含账号、路径和参数的 HTTP(S) 代理。") from None


# 固定 Google 令牌端点，拒绝重定向及额外授权
async def exchange(client: httpx.AsyncClient, form: dict[str, str]) -> dict[str, str]:
    response = await client.post(TOKEN_URL, data=form, follow_redirects=False)
    if not response.is_success:
        raise GmailError("Google 授权失败，请检查客户端或重新授权。")
    data = response.json()
    if not isinstance(data, dict) or data.get("scope") != SCOPE or not data.get("access_token"):
        raise GmailError("Google 未返回所需的单一邮件头只读权限。")
    return data


# 每次巡检只刷新一次，访问令牌只保留在本轮内存
@asynccontextmanager
async def _session(grant: dict[str, Any], transport: httpx.AsyncBaseTransport | None) -> AsyncIterator[httpx.AsyncClient]:
    async with gmail_client(transport) as client:
        data = await exchange(client, {
            "grant_type": "refresh_token", "client_id": grant["client_id"],
            "client_secret": grant["client_secret"], "refresh_token": grant["refresh_token"],
        })
        client.headers["Authorization"] = "Bearer " + data["access_token"]
        yield client


# 仅请求固定 Gmail 路径，404 只允许在历史过期或邮件已删除时处理
async def _get(client: httpx.AsyncClient, path: str, **params: Any) -> dict[str, Any]:
    response = await client.get(path, params=params)
    if response.status_code == 404 and (path == "history" or path.startswith("messages/")):
        raise FileNotFoundError
    if not response.is_success:
        raise GmailError(f"Gmail 读取失败（HTTP {response.status_code}）。")
    data = response.json()
    if not isinstance(data, dict):
        raise GmailError("Gmail 返回格式异常。")
    return data


# 只要求同步起点，避免把地址或邮箱统计带入自检；缺少起点不能判为成功
async def _profile_cursor(client: httpx.AsyncClient) -> str:
    profile = await _get(client, "profile", fields="historyId")
    cursor = profile.get("historyId")
    if not isinstance(cursor, str) or not cursor.isascii() or not cursor.isdecimal():
        raise GmailError("Gmail 账户响应格式异常。")
    return cursor


# 列表只取三类标签的交集，游标失效时也不请求正文
async def _important_ids(client: httpx.AsyncClient, *, preview: bool = False) -> list[str]:
    ids = []
    params: dict[str, Any] = {"labelIds": _LABELS, "maxResults": _MAX_ALERTS if preview else 500}
    while True:
        page = await _get(client, "messages", **params)
        ids.extend(item["id"] for item in page.get("messages", []))
        if preview or not page.get("nextPageToken"):
            return ids
        params["pageToken"] = page["nextPageToken"]


# profile 先于补扫，避免翻页期间抵达的新信被尚未处理的水位覆盖
async def _changes(client: httpx.AsyncClient, cursor: str) -> tuple[str, list[str]]:
    ids: dict[str, None] = {}
    params: dict[str, Any] = {"startHistoryId": cursor, "historyTypes": ["messageAdded", "labelAdded"]}
    while True:
        try:
            page = await _get(client, "history", **params)
        except FileNotFoundError:
            return await _profile_cursor(client), await _important_ids(client)
        for event in page.get("history", []):
            for item in event.get("messagesAdded", []) + event.get("labelsAdded", []):
                if "labelIds" not in item or set(item["labelIds"]).intersection(_LABELS):
                    ids[item["message"]["id"]] = None
        if not page.get("nextPageToken"):
            return page["historyId"], list(ids)
        params["pageToken"] = page["nextPageToken"]


# 邮件头是外部文本，去掉换行、卡片标记和可点击网址，避免伪造通知
def _plain(value: str, limit: int) -> str:
    try:
        value = str(make_header(decode_header(value)))
    except (HeaderParseError, LookupError, ValueError):
        return ""
    value = re.sub(r"(?i)(?:https?://|www\.)\S+", "（链接已隐藏）", value)
    return " ".join(re.sub(r"[^\w\s，。？！、：；（）-]", " ", value).split())[:limit]


# 以当前标签为准，已读、归档或已删除的邮件不再提醒
async def _header(client: httpx.AsyncClient, mid: str, since: int) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", mid):
        raise GmailError("Gmail 邮件标识无效。")
    try:
        msg = await _get(client, f"messages/{mid}", format="metadata", metadataHeaders=["From", "Subject"],
                         fields="id,labelIds,internalDate,payload(headers)")
    except FileNotFoundError:
        return ""
    labels = set(msg.get("labelIds", []))
    if not labels.issuperset(_LABELS) or labels.intersection({"SPAM", "TRASH", "SENT", "DRAFT"}):
        return ""
    if int(msg["internalDate"]) < since:
        return ""
    headers = {h["name"].lower(): h["value"] for h in msg["payload"].get("headers", [])}
    sender, addr = parseaddr(headers.get("from", ""))
    name = _plain(sender or addr.partition("@")[0], 36) or "未知发件人"
    subject = _plain(headers.get("subject", ""), 100) or "无主题"
    return f"• {name} ｜ {subject}"


# 单个本地授权仅绑定一个明确订阅的私聊，停用或换授权立刻使在途结果失效
class GmailAlerts:
    # 按需打开私密配置，不给未接入的实例创建网络会话
    def __init__(self, root: Path, *, now_fn: Callable[[], datetime], transport: httpx.AsyncBaseTransport | None = None):
        self._grant = root / "config/gmail.json"
        self._alerts = root / "config/gmail-alerts.json"
        self._now = now_fn
        self.transport = transport
        self._checkpoint: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._polling = False
        self.watch_status: Callable[[], Mapping[str, object]] | None = None
        self._revision = 0
        self._error = ""

    # 重新授权后绝不继承旧目标与历史游标
    def _read(self) -> tuple[dict[str, Any], dict[str, Any]]:
        grant = _load(self._grant)
        state = _load(self._alerts)
        return grant, state if grant.get("grant") and state.get("grant") == grant["grant"] else {}

    # 订阅是持久化偏好，当前是否能巡检必须现查运行时，避免热重载后继续声称在检查
    def _status(self, state: dict[str, Any], auth: str) -> str:
        watch = self.watch_status() if self.watch_status else {}
        if watch.get("running"):
            service = f"巡检运行中，间隔 {watch['watch_interval']:g} 秒。"
        elif watch.get("enabled") is False:
            service = "巡检已关闭，请将值班间隔设为正数。"
        else:
            service = "巡检未运行，请检查值班服务。"
        lines = [auth, "本会话订阅已开启。" if state else "本会话订阅未开启。", service]
        if state:
            stamp = state.get("last_success")
            last = datetime.fromtimestamp(stamp, SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M") if stamp else "尚无成功记录"
            lines.append(f"最近成功巡检（北京时间） {last}")
            if self._error:
                lines.append(f"上次巡检失败。{self._error}")
        return "\n".join([*lines, _USAGE])

    # 主动验证仅刷新访问令牌并读账户资料，错误不包含网络响应、凭据或邮箱地址
    async def _check(self, grant: dict[str, Any]) -> str:
        try:
            async with asyncio.timeout(20), _session(grant, self.transport) as client:
                await _profile_cursor(client)
        except GmailError as exc:
            return f"自检未通过。{exc}"
        except (TimeoutError, httpx.TimeoutException):
            return "自检超时，请检查 Google 网络连接和 Gmail 代理。"
        except httpx.HTTPError:
            return "自检连接失败，请检查 Google 网络连接和 Gmail 代理。"
        except (ValueError, TypeError, KeyError):
            return "自检未通过，请检查本机授权文件和 Google 响应格式。"
        return "Google 授权验证通过。"

    # 命令仅由已校验身份的私聊入口调用，不把邮件交给模型或聊天历史
    async def command(self, chat_id: str, arg: str) -> str:
        try:
            async with asyncio.timeout(25):
                return await self._command(chat_id, arg.strip().lower())
        except GmailError as exc:
            return str(exc)
        except (OSError, httpx.HTTPError, KeyError, TypeError, ValueError):
            return "Gmail 操作失败，请检查网络和本机授权。"

    # 首次订阅只记当前进度，重复开启不能覆盖未处理来信
    async def _command(self, chat_id: str, action: str) -> str:
        grant, state = self._read()
        if not grant:
            return self._status({}, _SETUP)
        if state and state["chat"] != chat_id:
            return "已绑定其他私聊，请先从原会话关闭。"
        if action == "check":
            revision = self._revision
            auth = await self._check(grant)
            current, latest = self._read()
            if revision != self._revision or current != grant or latest.get("chat") != state.get("chat"):
                return "Gmail 授权或订阅已变化，请重新自检。"
            return self._status(latest, auth)
        if action == "off":
            self._revision += 1
            _save(self._alerts, {})
            self._error = ""
            return "Gmail 提醒已关闭，本机授权仍保留。"
        if action == "on" and not state:
            revision = self._revision
            start = int(self._now().timestamp() * 1000)
            async with _session(grant, self.transport) as client:
                cursor = await _profile_cursor(client)
            if revision != self._revision or self._read() != (grant, state):
                return "Gmail 订阅已变化，请重新查询。"
            self._revision += 1
            state = {"grant": grant["grant"], "chat": chat_id, "cursor": cursor, "since": start, "seen": []}
            _save(self._alerts, state)
            self._error = ""
            return self._status(state, "Google 授权验证通过。仅提醒此后收到的重要未读邮件。")
        if action == "list" and state:
            revision = self._revision
            async with _session(grant, self.transport) as client:
                ids = await _important_ids(client, preview=True)
                lines = [await _header(client, mid, 0) for mid in ids]
            # 巡检更新游标不会改变授权与投递目标
            current, latest = self._read()
            if self._revision != revision or current != grant or latest.get("chat") != chat_id:
                return "Gmail 订阅已变化。"
            return "\n".join(filter(None, lines)) or "暂无重要未读邮件。"
        return self._status(state, "本机已有授权文件，未联网验证。")

    # 网络与外发故障均不推进游标，错误不含邮件或网络响应
    async def poll(self, channels: ChannelRegistry, available: Callable[[str], bool]) -> None:
        if self._polling or not self._alerts.exists():
            return
        self._polling = True
        revision = self._revision
        failure = ""
        try:
            async with asyncio.timeout(45):
                await self._poll(channels, available)
        except GmailError as exc:
            failure = str(exc)
        except (TimeoutError, httpx.TimeoutException):
            failure = "请求超时，请检查 Google 网络连接和 Gmail 代理。"
        except httpx.HTTPError:
            failure = "网络请求失败，请检查代理和网络连接。"
        except Exception:
            failure = "未能完成检查或投递，将在下次值班重试。"
        finally:
            self._polling = False
            # 等待 Gmail 返回期间用户可能已换绑，旧巡检结果不属于新订阅
            if failure and revision == self._revision:
                self._error = failure

    # 邮件仅投递直达属主，不走镜像、事件广播、共享待看或记忆沉淀
    async def _poll(self, channels: ChannelRegistry, available: Callable[[str], bool]) -> None:
        grant, state = self._read()
        # 送达后若写盘失败，只补写原订阅的进度，绝不复用到新授权
        if self._checkpoint:
            expected, updated = self._checkpoint
            if state == expected:
                _save(self._alerts, updated)
                state = updated
            self._checkpoint = None
        if not state or not available(chat := state["chat"]):
            return
        seen = dict.fromkeys(state["seen"])
        items: list[str] = []
        async with _session(grant, self.transport) as client:
            # 只保留未处理的 ID，大批积压分轮消化，避免单轮超时后永远重读第一页
            if state.get("pending"):
                cursor, ids = state["cursor"], state["pending"]
            else:
                cursor, ids = await _changes(client, state["cursor"])
            ids = [mid for mid in ids if mid not in seen]
            for start in range(0, min(_BATCH_SIZE, len(ids)), _MAX_ALERTS):
                if self._read() != (grant, state) or not available(chat):
                    return
                batch = ids[start:start + _MAX_ALERTS]
                lines = await asyncio.gather(*(_header(client, mid, state["since"]) for mid in batch))
                for mid, line in zip(batch, lines, strict=True):
                    if line:
                        items.append(line)
                        seen[mid] = None
        if self._read() != (grant, state) or not available(chat):
            return
        if items:
            text = f"Gmail · {len(items)} 封重要未读邮件\n" + "\n".join(items[:_MAX_ALERTS])
            if len(items) > _MAX_ALERTS:
                text += "\n其余请在 Gmail 收件箱查看。"
            await channels.deliver_outbound(OutboundMessage(chat_id=chat, text=text, source="proactive"))
        updated = dict(state, cursor=cursor, seen=list(seen)[-_SEEN_LIMIT:], pending=ids[_BATCH_SIZE:],
                       last_success=int(self._now().timestamp()))
        if items:
            self._checkpoint = (state, updated)
        if updated != state and self._read() == (grant, state):
            _save(self._alerts, updated)
        self._checkpoint = None
        self._error = ""
