"""纯异步 httpx 飞书开放平台 REST 客户端：单飞令牌刷新、长连接端点协商、卡片回退与有界附件收发。"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlparse

import httpx

from personal_assistant.assistant.attachments import MAX_ATTACHMENT_BYTES
from personal_assistant.assistant.channels.feishu_config import (
    DEFAULT_FEISHU_DOMAIN, redact_feishu_secrets, validate_feishu_domain,
)
from personal_assistant.assistant.channels.feishu_pbbp2 import (
    PERMANENT_AUTH_ERRCODES, PERMANENT_HANDSHAKE_CODES,
)

MAX_FEISHU_JSON_BYTES = 8 * 1024 * 1024
MAX_FEISHU_TEXT_CHUNK = 3600
_TOKEN_EXPIRED_CODES = frozenset({99991661, 99991663, 99991664})
_WS_PERMANENT_CODES = PERMANENT_HANDSHAKE_CODES | PERMANENT_AUTH_ERRCODES
_FILE_TYPE_BY_SUFFIX: dict[str, str] = {
    ".pdf": "pdf", ".doc": "doc", ".docx": "doc", ".xls": "xls",
    ".xlsx": "xls", ".ppt": "ppt", ".pptx": "ppt", ".opus": "opus", ".mp4": "mp4",
}

__all__ = ["FeishuAPIError", "FeishuClient", "FeishuWSEndpoint", "is_transient_feishu_error"]


# 飞书开放平台 REST API 异常：携带业务 code、HTTP 状态码与已脱敏中文说明
class FeishuAPIError(RuntimeError):
    # 初始化已脱敏 API 错误信息
    def __init__(self, message: str, *, code: int | None = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


# 判断飞书 API 错误是否为可自动重试的瞬态网络/限流/服务端异常
def is_transient_feishu_error(exc: FeishuAPIError) -> bool:
    if exc.code in _WS_PERMANENT_CODES:
        return False
    return exc.status_code is None or exc.status_code in {408, 429} or exc.status_code >= 500


# 长连接端点协商结果：动态 wss 地址与服务端下发心跳/重连配置
@dataclass(frozen=True, slots=True)
class FeishuWSEndpoint:
    url: str
    service_id: int
    ping_interval: float = 120.0
    reconnect_interval: float = 30.0
    reconnect_nonce: float = 10.0


# 将长回复按 <= max_len 字符优先沿空行或换行切分，避免单张卡片超限
def _split_text_chunks(text: str, max_len: int = MAX_FEISHU_TEXT_CHUNK) -> list[str]:
    remaining = str(text or "").strip()
    if not remaining:
        return []
    if len(remaining) <= max_len:
        return [remaining]
    chunks: list[str] = []
    min_cut = max(1, max_len // 2)
    while remaining:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            break
        window, cut = remaining[:max_len], -1
        for sep in ("\n\n", "\n", " "):
            pos = window.rfind(sep)
            if pos >= min_cut:
                cut = pos
                break
        if cut <= 0:
            cut = max_len
        piece = remaining[:cut].rstrip() or remaining[:max_len]
        chunks.append(piece)
        remaining = remaining[cut if piece != remaining[:max_len] else max_len :].lstrip()
    return chunks


# 根据文件名后缀映射飞书 im/v1/files 上传所需 file_type 枚举
def _resolve_feishu_file_type(filename: str) -> str:
    return _FILE_TYPE_BY_SUFFIX.get(Path(filename).suffix.lower(), "stream")


# 纯异步飞书开放平台 REST 客户端（禁环境变量代理与重定向，全链路脱敏）
class FeishuClient:
    # 初始化应用凭据、域名与底层异步 httpx 连接池（支持注入 transport 供回环单测）
    def __init__(
        self, app_id: str, app_secret: str, *,
        domain: str = DEFAULT_FEISHU_DOMAIN, timeout: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.app_id = str(app_id or "").strip()
        self._app_secret = str(app_secret or "").strip()
        self.domain = validate_feishu_domain(domain)
        self._token_lock = asyncio.Lock()
        self._cached_token = ""
        self._token_expire_at = 0.0
        self._owns_client = http_client is None
        self._closed = False
        if http_client is not None:
            self._client = http_client
        else:
            # 禁 follow_redirects 防止租户令牌随 3xx 泄漏；禁 trust_env 确保国内直连飞书不误走代理
            self._client = httpx.AsyncClient(
                follow_redirects=False, trust_env=False, transport=transport,
                timeout=httpx.Timeout(
                    connect=min(10.0, timeout), read=timeout, write=max(15.0, timeout), pool=10.0,
                ),
            )

    # 统一脱敏 app_secret、当前缓存令牌与飞书 URL/访问凭据
    def _redact(self, text: str) -> str:
        return redact_feishu_secrets(text, app_secret=self._app_secret, access_token=self._cached_token)

    # 返回当前内存缓存的租户访问令牌（仅供总线脱敏器注册擦除使用）
    @property
    def cached_token(self) -> str:
        return self._cached_token

    # 幂等关闭底层 httpx 连接池
    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owns_client:
                await self._client.aclose()

    # 有界读取响应体字节并解析为 JSON 字典
    async def _read_json(self, response: httpx.Response, *, context: str) -> dict[str, object]:
        if 300 <= response.status_code < 400:
            raise FeishuAPIError(
                f"飞书 {context} 拒绝跟随重定向（HTTP {response.status_code}）。",
                status_code=response.status_code,
            )
        buf = bytearray()
        async for chunk in response.aiter_bytes():
            if chunk:
                buf.extend(chunk)
                if len(buf) > MAX_FEISHU_JSON_BYTES:
                    raise FeishuAPIError(f"飞书 {context} 响应体超过上限。", status_code=response.status_code)
        try:
            decoded = json.loads(bytes(buf).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FeishuAPIError(
                f"飞书 {context} 返回非法 JSON：{self._redact(str(exc))}",
                status_code=response.status_code,
            ) from None
        if not isinstance(decoded, dict):
            raise FeishuAPIError(f"飞书 {context} 返回结构非对象。", status_code=response.status_code)
        return decoded

    # 校验响应状态与业务 code，失败时抛出已脱敏 FeishuAPIError
    def _ensure_ok(self, status: int, body: dict[str, object], context: str) -> int | None:
        raw_code = body.get("code")
        code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
        if status >= 400 or (code is not None and code != 0):
            msg = self._redact(str(body.get("msg") or f"HTTP {status}"))
            raise FeishuAPIError(f"飞书 {context} 失败（code={code}）：{msg}", code=code, status_code=status)
        return code

    # 发起无鉴权 POST JSON 请求（用于换取租户令牌与协商长连接端点）
    async def _post_public_json(
        self, path: str, payload: dict[str, object], *,
        headers: dict[str, str] | None = None, context: str,
    ) -> dict[str, object]:
        req_headers = {"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        try:
            async with self._client.stream(
                "POST", f"{self.domain}{path}", json=payload,
                headers=req_headers, follow_redirects=False,
            ) as resp:
                body, status = await self._read_json(resp, context=context), resp.status_code
        except FeishuAPIError:
            raise
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            raise FeishuAPIError(f"飞书 {context} 网络失败：{self._redact(str(exc))}") from None
        self._ensure_ok(status, body, context)
        return body

    # 单飞刷新并缓存 tenant_access_token（提前 120 秒过期）
    async def get_tenant_access_token(self, *, force_refresh: bool = False) -> str:
        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._cached_token and now < self._token_expire_at:
                return self._cached_token
            body = await self._post_public_json(
                "/open-apis/auth/v3/tenant_access_token/internal",
                {"app_id": self.app_id, "app_secret": self._app_secret}, context="tenant_access_token",
            )
            token = str(body.get("tenant_access_token") or "").strip()
            if not token:
                raise FeishuAPIError("飞书未返回有效的 tenant_access_token。")
            raw_expire = body.get("expire", 7200)
            is_num = isinstance(raw_expire, (int, float)) and not isinstance(raw_expire, bool)
            expire_sec = float(raw_expire) if is_num else 7200.0
            self._cached_token, self._token_expire_at = token, now + max(30.0, expire_sec - 120.0)
            return token

    # 协商并解析飞书 WebSocket 长连接地址与服务端下发心跳间隔
    async def fetch_ws_endpoint(self) -> FeishuWSEndpoint:
        body = await self._post_public_json(
            "/callback/ws/endpoint", {"AppID": self.app_id, "AppSecret": self._app_secret},
            headers={"locale": "zh"}, context="ws/endpoint",
        )
        data = body.get("data")
        ws_url = str(data.get("URL") or "").strip() if isinstance(data, dict) else ""
        if not isinstance(data, dict) or not ws_url:
            raise FeishuAPIError("飞书长连接端点响应缺少 data.URL。")
        service_id = 0
        for item in urlparse(ws_url).query.split("&"):
            if item.startswith("service_id="):
                val = item.split("=", 1)[1]
                if val.isascii() and val.isdigit():
                    service_id = int(val)
                    break
        conf = data.get("ClientConfig") if isinstance(data.get("ClientConfig"), dict) else {}
        return FeishuWSEndpoint(
            url=ws_url, service_id=service_id,
            ping_interval=max(10.0, float(conf.get("PingInterval", 120) or 120)),
            reconnect_interval=max(2.0, float(conf.get("ReconnectInterval", 30) or 30)),
            reconnect_nonce=max(0.0, float(conf.get("ReconnectNonce", 10) or 10)),
        )

    # 执行带 tenant_access_token 鉴权的 POST 请求（令牌过期自动强刷重试 1 次）
    async def _post_authed_json(
        self, path: str, *, json_payload: dict[str, object] | None = None,
        form_data: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None, context: str,
    ) -> dict[str, object]:
        for attempt in range(2):
            token = await self.get_tenant_access_token(force_refresh=(attempt == 1))
            headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
            try:
                async with self._client.stream(
                    "POST", f"{self.domain}{path}", json=json_payload, data=form_data,
                    files=files, headers=headers, follow_redirects=False,
                ) as resp:
                    body, status = await self._read_json(resp, context=context), resp.status_code
            except FeishuAPIError:
                raise
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                raise FeishuAPIError(f"飞书 {context} 网络失败：{self._redact(str(exc))}") from None
            if attempt == 0 and body.get("code") in _TOKEN_EXPIRED_CODES:
                continue
            self._ensure_ok(status, body, context)
            return body
        raise FeishuAPIError(f"飞书 {context} 令牌刷新后仍失败。")

    # 向指定 open_id 发送单条 IM 消息（msg_type + JSON 字符串 content）
    async def _send_im_message(
        self, receive_id: str, *, msg_type: str,
        content_obj: dict[str, object], receive_id_type: str = "open_id",
    ) -> dict[str, object]:
        path = f"/open-apis/im/v1/messages?receive_id_type={quote(receive_id_type, safe='')}"
        payload = {
            "receive_id": receive_id, "msg_type": msg_type,
            "content": json.dumps(content_obj, ensure_ascii=False),
        }
        return await self._post_authed_json(path, json_payload=payload, context=f"im.send({msg_type})")

    # 分段发送 Markdown 卡片消息（末段可附灰字用量脚注），遇 400 卡片拒收时自动回退纯文本
    async def send_formatted_message(
        self, receive_id: str, text: str, *,
        footer_plain: str = "", receive_id_type: str = "open_id",
    ) -> None:
        chunks = _split_text_chunks(text)
        footer = footer_plain.strip()
        for idx, chunk in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            elements: list[dict[str, object]] = [{"tag": "markdown", "content": chunk}]
            if is_last and footer:
                elements.append({"tag": "note", "elements": [{"tag": "plain_text", "content": footer}]})
            card = {"config": {"wide_screen_mode": True}, "elements": elements}
            try:
                await self._send_im_message(
                    receive_id, msg_type="interactive",
                    content_obj=card, receive_id_type=receive_id_type,
                )
            except FeishuAPIError as exc:
                if exc.status_code != 400:
                    raise
                plain = f"{chunk}\n\n{footer}" if (is_last and footer) else chunk
                await self._send_im_message(
                    receive_id, msg_type="text",
                    content_obj={"text": plain}, receive_id_type=receive_id_type,
                )

    # 上传消息图片获取 image_key 并发送图片消息
    async def upload_and_send_image(
        self, receive_id: str, raw: bytes, filename: str, media_type: str, *,
        receive_id_type: str = "open_id",
    ) -> None:
        body = await self._post_authed_json(
            "/open-apis/im/v1/images", form_data={"image_type": "message"},
            files={"image": (filename, raw, media_type or "image/png")}, context="im.upload_image",
        )
        data = body.get("data")
        image_key = str(data.get("image_key") or "").strip() if isinstance(data, dict) else ""
        if not image_key:
            raise FeishuAPIError("飞书上传图片未返回 image_key。")
        await self._send_im_message(
            receive_id, msg_type="image",
            content_obj={"image_key": image_key}, receive_id_type=receive_id_type,
        )

    # 上传工作区文件获取 file_key 并发送文件消息
    async def upload_and_send_file(
        self, receive_id: str, raw: bytes, filename: str, media_type: str, *,
        receive_id_type: str = "open_id",
    ) -> None:
        form = {"file_type": _resolve_feishu_file_type(filename), "file_name": filename}
        body = await self._post_authed_json(
            "/open-apis/im/v1/files", form_data=form,
            files={"file": (filename, raw, media_type or "application/octet-stream")},
            context="im.upload_file",
        )
        data = body.get("data")
        file_key = str(data.get("file_key") or "").strip() if isinstance(data, dict) else ""
        if not file_key:
            raise FeishuAPIError("飞书上传文件未返回 file_key。")
        await self._send_im_message(
            receive_id, msg_type="file",
            content_obj={"file_key": file_key}, receive_id_type=receive_id_type,
        )

    # 有界流式下载用户消息内嵌的图片或文件资源（超 max_bytes 立即中止并禁 3xx）
    async def download_message_resource(
        self, message_id: str, file_key: str, *,
        resource_type: Literal["image", "file"], max_bytes: int = MAX_ATTACHMENT_BYTES,
    ) -> bytes:
        msg_id = quote(message_id.strip(), safe="")
        res_key = quote(file_key.strip(), safe="")
        url = (
            f"{self.domain}/open-apis/im/v1/messages/{msg_id}"
            f"/resources/{res_key}?type={resource_type}"
        )
        for attempt in range(2):
            token = await self.get_tenant_access_token(force_refresh=(attempt == 1))
            try:
                async with self._client.stream(
                    "GET", url, headers={"Authorization": f"Bearer {token}"}, follow_redirects=False,
                ) as resp:
                    if 300 <= resp.status_code < 400:
                        raise FeishuAPIError(
                            f"飞书资源下载拒绝跟随重定向（HTTP {resp.status_code}）。",
                            status_code=resp.status_code,
                        )
                    if resp.status_code >= 400:
                        err_body = await self._read_json(resp, context="im.resource")
                        if attempt == 0 and err_body.get("code") in _TOKEN_EXPIRED_CODES:
                            continue
                        self._ensure_ok(resp.status_code, err_body, "im.resource")
                    cl_raw = (resp.headers.get("Content-Length") or "").strip()
                    if cl_raw.isascii() and cl_raw.isdigit() and int(cl_raw) > max_bytes:
                        raise ValueError(f"飞书附件大小超过 {max_bytes} 字节上限，已拒绝下载。")
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        if chunk:
                            buf.extend(chunk)
                            if len(buf) > max_bytes:
                                raise ValueError(f"飞书附件大小超过 {max_bytes} 字节上限，已中止下载。")
                    return bytes(buf)
            except (FeishuAPIError, ValueError):
                raise
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                raise FeishuAPIError(f"飞书资源下载网络失败：{self._redact(str(exc))}") from None
        raise FeishuAPIError("飞书资源下载令牌刷新后仍失败。")
