"""零第三方依赖纯异步 RFC 6455 WebSocket 客户端：预读缓冲防粘包、掩码发送、自动 PING/PONG 与有界帧读取。"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import os
import ssl
import struct
from urllib.parse import urlparse

from personal_assistant.assistant.channels.feishu_pbbp2 import (
    MAX_WS_MESSAGE_BYTES,
    PERMANENT_AUTH_ERRCODES,
    PERMANENT_HANDSHAKE_CODES,
    FeishuWSAuthError,
    FeishuWSError,
)

MAX_WS_HANDSHAKE_BYTES = 32 * 1024
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

__all__ = ["AsyncFeishuWebSocket"]


# 解析握手失败响应头并区分永久鉴权/连接超限错误与瞬态错误
def _raise_handshake_error(status: int, headers: dict[str, str]) -> None:
    hs_status = headers.get("handshake-status", "")
    hs_msg = headers.get("handshake-msg", "") or f"HTTP {status}"
    if hs_status.isascii() and hs_status.isdigit():
        code = int(hs_status)
        auth_err = headers.get("handshake-autherrcode", "")
        is_auth_perm = (
            auth_err.isascii()
            and auth_err.isdigit()
            and int(auth_err) in PERMANENT_AUTH_ERRCODES
        )
        if code in PERMANENT_HANDSHAKE_CODES or is_auth_perm:
            raise FeishuWSAuthError(
                f"飞书长连接鉴权或配额被拒（code={code}）：{hs_msg}",
                status_code=code,
            )
        raise FeishuWSError(
            f"飞书长连接握手失败（code={code}）：{hs_msg}",
            status_code=code,
        )
    if status in {401, 403}:
        raise FeishuWSAuthError(
            f"飞书长连接握手被拒（HTTP {status}）：{hs_msg}",
            status_code=status,
        )
    raise FeishuWSError(
        f"飞书长连接握手失败（HTTP {status}）：{hs_msg}",
        status_code=status,
    )


# 纯异步 RFC 6455 WebSocket 客户端：零外部包、预读缓冲防粘包、掩码发送与有界帧读取
class AsyncFeishuWebSocket:
    # 初始化底层连接读写句柄与帧接收缓冲
    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        prebuf: bytes = b"",
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._prebuf = bytearray(prebuf)
        self._write_lock = asyncio.Lock()
        self._closed = False

    # 建连并完成 RFC 6455 Upgrade 握手（保留 \r\n\r\n 之后同包到达的粘连帧字节）
    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        connect_timeout: float = 15.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> AsyncFeishuWebSocket:
        parsed = urlparse(url)
        scheme, host = parsed.scheme.lower(), parsed.hostname or ""
        if not host:
            raise FeishuWSError("飞书 WebSocket URL 缺少主机名。")
        if scheme == "wss":
            port = parsed.port or 443
            ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
        elif scheme == "ws" and host in _LOOPBACK_HOSTS:
            port, ctx = parsed.port or 80, None
        else:
            raise FeishuWSError("仅允许 wss:// 飞书长连接（回环测试除外）。")
        path = f"{parsed.path or '/'}{'?' + parsed.query if parsed.query else ''}"
        host_header = f"[{host}]" if ":" in host else host
        if (scheme == "wss" and port != 443) or (scheme == "ws" and port != 80):
            host_header = f"{host_header}:{port}"
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ctx, server_hostname=host if ctx else None),
            timeout=connect_timeout,
        )
        try:
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            writer.write(req)
            await asyncio.wait_for(writer.drain(), timeout=connect_timeout)
            raw_buf = bytearray()
            while b"\r\n\r\n" not in raw_buf:
                chunk = await asyncio.wait_for(reader.read(4096), timeout=connect_timeout)
                if not chunk:
                    raise FeishuWSError("飞书 WebSocket 握手被服务端提前关闭。")
                raw_buf.extend(chunk)
                if b"\r\n\r\n" not in raw_buf and len(raw_buf) > MAX_WS_HANDSHAKE_BYTES:
                    raise FeishuWSError("飞书 WebSocket 握手响应头超过大小上限。")
            head_raw, leftover = bytes(raw_buf).split(b"\r\n\r\n", 1)
            lines = head_raw.decode("iso-8859-1", errors="replace").split("\r\n")
            parts = lines[0].split(" ", 2)
            status = (
                int(parts[1])
                if len(parts) >= 2 and parts[1].isascii() and parts[1].isdigit()
                else 0
            )
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            if status != 101:
                _raise_handshake_error(status, headers)
            accept_digest = hashlib.sha1(
                (ws_key + _WS_MAGIC_GUID).encode("ascii")
            ).digest()
            expected = base64.b64encode(accept_digest).decode("ascii")
            if headers.get("sec-websocket-accept", "") != expected:
                raise FeishuWSError("飞书 WebSocket Sec-WebSocket-Accept 校验失败。")
            return cls(reader, writer, prebuf=leftover)
        except BaseException:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            raise

    # 从预读缓冲区优先消费精确字节数，避免握手响应同包粘连帧丢失
    async def _read_exact(self, count: int) -> bytes:
        if count == 0:
            return b""
        if len(self._prebuf) >= count:
            out = bytes(self._prebuf[:count])
            del self._prebuf[:count]
            return out
        out_buf = bytearray(self._prebuf)
        self._prebuf.clear()
        try:
            out_buf.extend(await self._reader.readexactly(count - len(out_buf)))
        except asyncio.IncompleteReadError as exc:
            raise ConnectionError("WebSocket 连接已关闭。") from exc
        return bytes(out_buf)

    # 读取单条 RFC 6455 物理帧并校验服务端未违规掩码及长度上限
    async def _read_one_frame(self) -> tuple[bool, int, bytes]:
        b0, b1 = await self._read_exact(2)
        fin, opcode, masked, length = bool(b0 & 0x80), b0 & 0x0F, bool(b1 & 0x80), b1 & 0x7F
        if length == 126:
            (length,) = struct.unpack("!H", await self._read_exact(2))
        elif length == 127:
            (length,) = struct.unpack("!Q", await self._read_exact(8))
        if length > MAX_WS_MESSAGE_BYTES:
            raise FeishuWSError("飞书 WebSocket 单帧超过安全上限。")
        if opcode >= 0x8 and (not fin or length > 125):
            raise FeishuWSError("非法的 WebSocket 控制帧。")
        if masked:
            raise FeishuWSError("服务端返回了带掩码的非法 WebSocket 帧。")
        return fin, opcode, await self._read_exact(length)

    # 串行发送带 4 字节随机掩码的客户端 RFC 6455 帧
    async def _send_raw_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            raise ConnectionError("WebSocket 已关闭。")
        length = len(payload)
        head = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            head.append(0x80 | length)
        elif length <= 0xFFFF:
            head.append(0x80 | 126)
            head.extend(struct.pack("!H", length))
        else:
            head.append(0x80 | 127)
            head.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        masked_body = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        async with self._write_lock:
            if self._closed:
                raise ConnectionError("WebSocket 已关闭。")
            self._writer.write(bytes(head) + mask + masked_body)
            await self._writer.drain()

    # 发送二进制数据帧
    async def send_binary(self, payload: bytes) -> None:
        await self._send_raw_frame(0x2, payload)

    # 接收下一条完整二进制消息（自动响应 WS PING 并在收到 CLOSE 时抛 ConnectionError）
    async def recv_binary(self) -> bytes:
        chunks: list[bytes] = []
        total, reading_data = 0, False
        while True:
            fin, opcode, payload = await self._read_one_frame()
            if opcode == 0x9:
                await self._send_raw_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                with contextlib.suppress(Exception):
                    await self._send_raw_frame(0x8, b"")
                await self.aclose()
                raise ConnectionError("飞书 WebSocket 服务端关闭连接。")
            if opcode in {0x1, 0x2}:
                if reading_data:
                    raise FeishuWSError("收到重叠的 WebSocket 数据帧。")
                reading_data, chunks, total = True, [payload], len(payload)
            elif opcode == 0x0:
                if not reading_data:
                    raise FeishuWSError("收到孤立的 WebSocket 续帧。")
                total += len(payload)
                if total > MAX_WS_MESSAGE_BYTES:
                    raise FeishuWSError("飞书 WebSocket 分片消息超过安全上限。")
                chunks.append(payload)
            else:
                raise FeishuWSError(f"未知的 WebSocket opcode：{opcode}")
            if fin:
                return b"".join(chunks)

    # 幂等关闭底层 TCP/TLS 连接并释放缓冲
    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()
