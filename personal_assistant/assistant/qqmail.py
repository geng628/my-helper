"""仅在固定 QQ IMAP 端点读取未读邮件头，按接入时的 UID 起点提醒。"""
from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from email import policy
from email.parser import BytesHeaderParser
from pathlib import Path
from typing import Any

from personal_assistant.assistant.channels.feishu_config import DEFAULT_FEISHU_DOMAIN, FeishuStoredConfig
from personal_assistant.assistant.watchman import WatchmanPolicy, is_quiet_hour
from personal_assistant.shared.primitives import atomic_write_text, ensure_private_dir, now_shanghai, reject_symlink

_KEYWORDS = ("面试", "截止", "请确认", "笔试", "答辩", "录取", "interview", "deadline", "please confirm")
_CONFIG = "qqmail.json"
_MAX_FETCH = 25
_MAX_ITEMS = 5
_MAX_HEADER = 64 * 1024


# 服务器可能回显登录参数或信件内容，异常只给固定诊断
class MailError(ValueError):
    pass


# 固定一个收件箱、串行指令，字面量按实际字节数读取，不把邮件中的换行解释成协议控制行
class _Inbox:
    # 无并行流水线，标记只在本次连接中有效
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self.seq = 0

    # 只接受带本轮标记的成功响应，断开、拒绝和格式错误都不推进进度
    async def request(self, command: str) -> tuple[bytes, bytes]:
        self.seq += 1
        tag = f"A{self.seq:04d}".encode()
        self.writer.write(tag + b" " + command.encode("ascii") + b"\r\n")
        await self.writer.drain()
        lines = bytearray()
        literal = b""
        fetch_record = b""
        while len(lines) < 512 * 1024:
            line = await self.reader.readuntil(b"\r\n")
            if line.startswith(tag + b" "):
                if line.split()[1:2] != [b"OK"]:
                    raise MailError("QQ 邮箱拒绝请求，请检查 IMAP 服务与授权码。")
                return fetch_record or bytes(lines), literal
            lines.extend(line)
            match = re.search(rb"\{(\d+)\}\r\n$", line)
            if match:
                size = int(match[1])
                if fetch_record or size > _MAX_HEADER or not re.match(rb"^\* \d+ FETCH \(", line, re.I):
                    raise MailError("邮件头超出读取范围。")
                literal = await self.reader.readexactly(size)
                # 只配对字面量所属的 FETCH，其他邮件异步上报的 FLAGS 不参与本封判断
                tail = await self.reader.readuntil(b"\r\n")
                if not tail.endswith(b")\r\n"):
                    raise MailError("邮件头响应不完整。")
                fetch_record = line + tail
        raise MailError("IMAP 响应过长。")

    # EXAMINE 使服务器以只读方式打开收件箱；UIDVALIDITY 变化后旧序号不能再用于去重
    async def examine(self) -> tuple[int, int]:
        raw, _ = await self.request("EXAMINE INBOX")
        validity = re.search(rb"\[UIDVALIDITY (\d+)\]", raw, re.I)
        next_uid = re.search(rb"\[UIDNEXT (\d+)\]", raw, re.I)
        if not validity or not next_uid:
            raise MailError("服务器未返回收件箱同步标识。")
        return int(validity[1]), int(next_uid[1])

    # 空区间不要发反向范围查询，否则 IMAP 会把上轮最后一封再次选中
    async def search(self, start: int, stop: int, *, starred: bool) -> list[int]:
        if start >= stop:
            return []
        flags = "UNSEEN FLAGGED" if starred else "UNSEEN"
        raw, _ = await self.request(f"UID SEARCH {flags} UID {start}:{stop - 1}")
        found = re.search(rb"^\* SEARCH([ 0-9]*)\r\n", raw, re.I | re.M)
        if not found:
            raise MailError("未能确认未读邮件列表。")
        return sorted({int(x) for x in found[1].split() if start <= int(x) < stop})

    # 只取两个邮件头，投递前复核已读标志；星标与主题匹配按或关系合并
    async def item(self, uid: int) -> str:
        raw, data = await self.request(f"UID FETCH {uid} (UID FLAGS BODY.PEEK[HEADER.FIELDS (FROM SUBJECT)]<0.{_MAX_HEADER}>)")
        if not raw and not data:
            return ""
        found = re.search(rb"\bUID (\d+)\b", raw, re.I)
        flags = re.search(rb"\bFLAGS \(([^)]*)\)", raw, re.I)
        if not found or int(found[1]) != uid or not flags or not data:
            raise MailError("邮件头与请求不匹配。")
        status = flags[1].lower().split()
        if b"\\seen" in status or b"\\deleted" in status:
            return ""
        msg = BytesHeaderParser(policy=policy.default).parsebytes(data)
        subject = _plain(str(msg.get("Subject", "")))
        starred = b"\\flagged" in status
        if not starred and not any(word in subject.casefold() for word in _KEYWORDS):
            return ""
        sender = _plain(str(msg.get("From", "")))
        return f"• {'★ ' if starred else ''}{sender[:60] or '未知发件人'} ｜ {subject[:120] or '无主题'}"


# 飞书通知用纯文本，不让外部邮件头插入伪造分行、链接或提及标记
def _plain(raw: str) -> str:
    raw = re.sub(r"(?i)(?:https?://|www\.)\S+", "（链接已隐藏）", raw)
    return " ".join(re.sub(r"[^\w\s，。？！、：；（）-]", " ", raw).split())


# 固定 TLS 端点并验证主机名，授权码不能作为命令或地址的一部分注入
@asynccontextmanager
async def _connect(account: str, code: str) -> AsyncIterator[_Inbox]:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}@qq\.com", account) or not re.fullmatch(r"[A-Za-z0-9]{16}", code):
        raise MailError("需要完整的 @qq.com 地址和 16 位客户端授权码。")
    async with asyncio.timeout(60):
        reader, writer = await asyncio.open_connection("imap.qq.com", 993, ssl=ssl.create_default_context(),
                                                       limit=512 * 1024)
        try:
            greeting = await reader.readuntil(b"\r\n")
            if not greeting.startswith(b"* OK"):
                raise MailError("QQ 邮箱当前不可用。")
            box = _Inbox(reader, writer)
            await box.request(f'LOGIN "{account}" "{code}"')
            yield box
            await box.request("LOGOUT")
        finally:
            writer.close()


# 即使飞书已解绑或 QQ 凭据失效，本机也应能清除授权
def disable(root: Path) -> None:
    path = root / "config" / _CONFIG
    reject_symlink(path.parent)
    reject_symlink(path)
    if path.is_file():
        atomic_write_text(path, "{}", mode=0o600)


# 私有授权、收件人和同步进度单次原子提交，避免换号后旧邮件流向另一个私聊
class QQMail:
    # 配置只允许指向单人绑定的飞书官方接口
    def __init__(self, root: Path, owner: FeishuStoredConfig, *, now_fn: Callable[[], datetime] = now_shanghai):
        if not owner.enabled or not owner.allowed_open_id or owner.domain != DEFAULT_FEISHU_DOMAIN:
            raise MailError("请先配置飞书官方私聊通道。")
        self.path = root / "config" / _CONFIG
        self.owner = owner
        self.now = now_fn

    # 订阅停用时不访问 QQ；换机器人、换收件人均需手动重新绑定
    def _read(self) -> dict[str, Any]:
        reject_symlink(self.path.parent)
        reject_symlink(self.path)
        if not self.path.exists():
            return {}
        st = self.path.stat()
        if not self.path.is_file() or st.st_nlink != 1 or (os.name == "posix" and st.st_mode & 0o077):
            raise MailError("请检查 QQ 邮箱配置权限。")
        cfg = json.loads(self.path.read_text(encoding="utf-8"))
        if cfg and (cfg["app"] != self.owner.app_id or cfg["chat"] != self.owner.chat_id):
            raise MailError("飞书绑定已变化，请重新设置。")
        return cfg

    # 仅本机私密目录可读，不在磁盘留存邮件文本
    def _save(self, data: dict[str, Any]) -> None:
        ensure_private_dir(self.path.parent)
        reject_symlink(self.path)
        atomic_write_text(self.path, json.dumps(data), mode=0o600)

    # 接入时记录下一封的 UID，避免历史未读涌入；失败保留上一次配置
    async def setup(self, account: str, code: str) -> None:
        async with _connect(account, code) as box:
            validity, start = await box.examine()
        self._save(dict(account=account, code=code, chat=self.owner.chat_id, app=self.owner.app_id,
                        validity=validity, first=start, cursor=start, notified=[]))

    # 手动自检不推进游标、不读邮件头也不向飞书发消息
    async def check(self) -> bool:
        cfg = self._read()
        if not cfg:
            return False
        async with _connect(cfg["account"], cfg["code"]) as box:
            await self._bounds(box, cfg)
        return True

    # 新旧 UID 命名空间不能混用，异常时保留原状态等待重新确认
    async def _bounds(self, box: _Inbox, cfg: dict[str, Any]) -> int:
        validity, end = await box.examine()
        if validity != cfg["validity"] or end < cfg["cursor"]:
            raise MailError("收件箱同步标识已重置，请重新设置。")
        return end

    # 网络等待可能跨入静默时段，所以投递前也检查一次
    def _quiet(self) -> bool:
        policy = WatchmanPolicy()
        return is_quiet_hour(self.now(), quiet_start_hour=policy.quiet_start_hour, quiet_end_hour=policy.quiet_end_hour)

    # 新信查主题，已扫描的未读信只复查星标，失败不记为已送达
    async def poll(self, deliver: Callable[[str], Awaitable[None]]) -> int:
        cfg = self._read()
        if not cfg or self._quiet():
            return 0
        sent = set(cfg["notified"])
        cursor = cfg["cursor"]
        items = []
        async with _connect(cfg["account"], cfg["code"]) as box:
            end = await self._bounds(box, cfg)
            fresh = await box.search(cursor, end, starred=False)
            stars = await box.search(cfg["first"], cursor, starred=True)
            pending = [n for n in stars if n not in sent] + fresh
            for uid in pending[:_MAX_FETCH]:
                line = await box.item(uid)
                if uid >= cursor:
                    cursor = uid + 1
                if line:
                    items.append(line)
                    sent.add(uid)
                    if len(items) == _MAX_ITEMS:
                        break
            else:
                if len(pending) <= _MAX_FETCH:
                    cursor = end
        if self._quiet() or self._read() != cfg:
            return 0
        if items:
            await deliver("QQ 邮箱 · 重要未读提醒\n" + "\n".join(items))
        if self._read() == cfg and (cursor != cfg["cursor"] or items):
            self._save(dict(cfg, cursor=cursor, notified=sorted(sent)))
        return len(items)
