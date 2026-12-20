"""飞书 pbbp2 Protobuf 二进制帧编解码、gzip 有界解压与分片合包器（零第三方依赖）。"""
from __future__ import annotations

import json
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass

FRAME_TYPE_CONTROL = 0
FRAME_TYPE_DATA = 1
MSG_TYPE_PING = "ping"
MSG_TYPE_PONG = "pong"
MSG_TYPE_EVENT = "event"

MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024
MAX_INFLIGHT_FRAGMENTS = 64
MAX_FRAGMENT_SUM = 1024
FRAGMENT_TTL_SECONDS = 10.0
PERMANENT_HANDSHAKE_CODES = frozenset({403, 514})
PERMANENT_AUTH_ERRCODES = frozenset({1000040344, 1000040350})

__all__ = [
    "FRAME_TYPE_CONTROL",
    "FRAME_TYPE_DATA",
    "FeishuFrame",
    "FeishuFrameCombiner",
    "FeishuWSAuthError",
    "FeishuWSError",
    "MAX_WS_MESSAGE_BYTES",
    "MSG_TYPE_EVENT",
    "MSG_TYPE_PING",
    "MSG_TYPE_PONG",
    "PERMANENT_AUTH_ERRCODES",
    "PERMANENT_HANDSHAKE_CODES",
    "build_ack_frame",
    "build_ping_frame",
    "decode_frame_payload",
    "decode_pbbp2_frame",
    "encode_pbbp2_frame",
]


# 飞书 WebSocket 运行期或协议异常基类
class FeishuWSError(RuntimeError):
    # 初始化异常描述与可选握手状态码
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# 飞书 WebSocket 永久鉴权或连接数超限异常（禁止无意义高频退避重试）
class FeishuWSAuthError(FeishuWSError):
    pass


# 飞书 pbbp2 二进制消息帧结构（字段编号严格对齐官方 pbbp2.proto）
@dataclass(frozen=True, slots=True)
class FeishuFrame:
    seq_id: int = 0
    log_id: int = 0
    service: int = 0
    method: int = FRAME_TYPE_DATA
    headers: tuple[tuple[str, str], ...] = ()
    payload_encoding: str = ""
    payload_type: str = ""
    payload: bytes = b""
    log_id_new: str = ""

    # 按键名读取首个匹配 Header 值（缺失时返回默认值）
    def header(self, key: str, default: str = "") -> str:
        for k, v in self.headers:
            if k == key:
                return v
        return default


# 编码无符号 Protobuf varint 整数
def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


# 从缓冲指定偏移解码 Protobuf varint 整数并返回（数值, 新偏移）
def _decode_varint(data: bytes, pos: int) -> tuple[int, int]:
    result, shift, end = 0, 0, len(data)
    while pos < end:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise FeishuWSError("pbbp2 varint 字段长度越界。")
    raise FeishuWSError("pbbp2 varint 数据被截断。")


# 编码单个 length-delimited 字段（wire type = 2）
def _encode_ld_field(field_no: int, raw: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(raw)) + raw


# 从指定偏移读取 length-delimited 字节片段并返回（内容, 新偏移）
def _decode_ld_bytes(data: bytes, pos: int) -> tuple[bytes, int]:
    length, pos = _decode_varint(data, pos)
    end = pos + length
    if length < 0 or end > len(data):
        raise FeishuWSError("pbbp2 length-delimited 字段越界。")
    return data[pos:end], end


# 按 Protobuf wire type 安全跳过未知字段以保障前向兼容
def _skip_field(data: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        return _decode_varint(data, pos)[1]
    if wire_type == 1:
        if pos + 8 > len(data):
            raise FeishuWSError("pbbp2 64 位未知字段截断。")
        return pos + 8
    if wire_type == 2:
        return _decode_ld_bytes(data, pos)[1]
    if wire_type == 5:
        if pos + 4 > len(data):
            raise FeishuWSError("pbbp2 32 位未知字段截断。")
        return pos + 4
    raise FeishuWSError(f"不支持的 pbbp2 wire type：{wire_type}")


# 解码单个 pbbp2.Header 子消息（1=key, 2=value）
def _decode_header(raw: bytes) -> tuple[str, str]:
    key, value, pos, end = "", "", 0, len(raw)
    while pos < end:
        tag, pos = _decode_varint(raw, pos)
        field_no, wire_type = tag >> 3, tag & 0x07
        if field_no == 1 and wire_type == 2:
            b, pos = _decode_ld_bytes(raw, pos)
            key = b.decode("utf-8", errors="replace")
        elif field_no == 2 and wire_type == 2:
            b, pos = _decode_ld_bytes(raw, pos)
            value = b.decode("utf-8", errors="replace")
        else:
            pos = _skip_field(raw, pos, wire_type)
    return key, value


# 将 FeishuFrame 编码为官方兼容的 pbbp2 二进制帧字节流
def encode_pbbp2_frame(frame: FeishuFrame) -> bytes:
    parts = [
        _encode_varint((1 << 3) | 0) + _encode_varint(frame.seq_id),
        _encode_varint((2 << 3) | 0) + _encode_varint(frame.log_id),
        _encode_varint((3 << 3) | 0) + _encode_varint(frame.service),
        _encode_varint((4 << 3) | 0) + _encode_varint(frame.method),
    ]
    for k, v in frame.headers:
        hdr = _encode_ld_field(1, k.encode("utf-8")) + _encode_ld_field(2, v.encode("utf-8"))
        parts.append(_encode_ld_field(5, hdr))
    for field_no, text in ((6, frame.payload_encoding), (7, frame.payload_type), (9, frame.log_id_new)):
        if text:
            parts.append(_encode_ld_field(field_no, text.encode("utf-8")))
    if frame.payload:
        parts.append(_encode_ld_field(8, frame.payload))
    return b"".join(parts)


# 将 pbbp2 二进制帧解码为 FeishuFrame（遇未知字段按 wire type 跳过）
def decode_pbbp2_frame(data: bytes) -> FeishuFrame:
    seq_id = log_id = service = method = 0
    headers: list[tuple[str, str]] = []
    payload_encoding = payload_type = log_id_new = ""
    payload, pos, end = b"", 0, len(data)
    while pos < end:
        tag, pos = _decode_varint(data, pos)
        field_no, wire_type = tag >> 3, tag & 0x07
        if field_no == 1 and wire_type == 0:
            seq_id, pos = _decode_varint(data, pos)
        elif field_no == 2 and wire_type == 0:
            log_id, pos = _decode_varint(data, pos)
        elif field_no == 3 and wire_type == 0:
            raw_svc, pos = _decode_varint(data, pos)
            service = raw_svc - (1 << 64) if raw_svc >= (1 << 63) else raw_svc
        elif field_no == 4 and wire_type == 0:
            raw_m, pos = _decode_varint(data, pos)
            method = raw_m - (1 << 64) if raw_m >= (1 << 63) else raw_m
        elif field_no == 5 and wire_type == 2:
            raw_hdr, pos = _decode_ld_bytes(data, pos)
            headers.append(_decode_header(raw_hdr))
        elif field_no == 6 and wire_type == 2:
            b, pos = _decode_ld_bytes(data, pos)
            payload_encoding = b.decode("utf-8", errors="replace")
        elif field_no == 7 and wire_type == 2:
            b, pos = _decode_ld_bytes(data, pos)
            payload_type = b.decode("utf-8", errors="replace")
        elif field_no == 8 and wire_type == 2:
            payload, pos = _decode_ld_bytes(data, pos)
        elif field_no == 9 and wire_type == 2:
            b, pos = _decode_ld_bytes(data, pos)
            log_id_new = b.decode("utf-8", errors="replace")
        else:
            pos = _skip_field(data, pos, wire_type)
    return FeishuFrame(seq_id, log_id, service, method, tuple(headers), payload_encoding, payload_type, payload, log_id_new)


# 构造飞书长连接应用层心跳 PING 控制帧
def build_ping_frame(service_id: int) -> FeishuFrame:
    return FeishuFrame(seq_id=0, log_id=0, service=int(service_id), method=FRAME_TYPE_CONTROL, headers=(("type", MSG_TYPE_PING),))


# 基于原数据帧构造极速 ACK 响应帧（追加 biz_rt 耗时并写入 JSON code）
def build_ack_frame(frame: FeishuFrame, *, code: int = 200, biz_rt_ms: int = 0) -> FeishuFrame:
    headers = (*frame.headers, ("biz_rt", str(max(0, int(biz_rt_ms)))))
    body = json.dumps({"code": int(code)}).encode("utf-8")
    return FeishuFrame(frame.seq_id, frame.log_id, frame.service, frame.method, headers, "", frame.payload_type, body, frame.log_id_new)


# 将帧载荷按可选 gzip 编码有界解压（严格上限 max_bytes 防御压缩炸弹）
def decode_frame_payload(frame: FeishuFrame, raw_payload: bytes, *, max_bytes: int = MAX_WS_MESSAGE_BYTES) -> bytes:
    if frame.payload_encoding.lower() != "gzip":
        if len(raw_payload) > max_bytes:
            raise FeishuWSError(f"飞书事件载荷超过上限（{max_bytes} 字节）。")
        return raw_payload
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    chunks: list[bytes] = []
    total = 0
    try:
        pending = raw_payload
        while pending:
            out = decompressor.decompress(pending, max_bytes + 1 - total)
            total += len(out)
            if total > max_bytes:
                raise FeishuWSError("飞书 gzip 载荷解压后超过安全上限。")
            chunks.append(out)
            pending = decompressor.unconsumed_tail
        tail = decompressor.flush()
        total += len(tail)
        if total > max_bytes:
            raise FeishuWSError("飞书 gzip 载荷解压后超过安全上限。")
        chunks.append(tail)
    except zlib.error as exc:
        raise FeishuWSError(f"飞书 gzip 载荷损坏：{exc}") from None
    return b"".join(chunks)


# 有界分片合包器：按 message_id/sum/seq 缓存多片事件载荷并定期清理过期分片
class FeishuFrameCombiner:
    # 初始化在途消息数、单消息总字节与超时上限
    def __init__(
        self,
        *,
        max_inflight: int = MAX_INFLIGHT_FRAGMENTS,
        max_bytes: int = MAX_WS_MESSAGE_BYTES,
        ttl_seconds: float = FRAGMENT_TTL_SECONDS,
    ) -> None:
        self._max_inflight = max_inflight
        self._max_bytes = max_bytes
        self._ttl_seconds = ttl_seconds
        self._pending: OrderedDict[str, tuple[float, int, list[bytes | None], int]] = OrderedDict()

    # 清除超过 TTL 的残缺分片防止内存滞留
    def _prune(self, now: float) -> None:
        for k in [k for k, (ts, _, _, _) in self._pending.items() if now - ts >= self._ttl_seconds]:
            self._pending.pop(k, None)

    # 推送单帧并返回完整重组后的载荷字节（尚未收齐时返回 None）
    def push(self, frame: FeishuFrame) -> bytes | None:
        try:
            total_parts, part_seq = int(frame.header("sum", "1")), int(frame.header("seq", "0"))
        except ValueError:
            raise FeishuWSError("飞书分片头 sum/seq 不是合法整数。") from None
        if total_parts <= 1:
            return frame.payload
        if total_parts > MAX_FRAGMENT_SUM or not (0 <= part_seq < total_parts):
            raise FeishuWSError("飞书分片头 sum/seq 越界。")
        msg_id = frame.header("message_id")
        if not msg_id:
            raise FeishuWSError("飞书分片消息缺少 message_id。")
        now = time.monotonic()
        self._prune(now)
        entry = self._pending.get(msg_id)
        if entry is None:
            while len(self._pending) >= self._max_inflight:
                self._pending.popitem(last=False)
            slots: list[bytes | None] = [None] * total_parts
            size = 0
        else:
            _, prev_sum, slots, size = entry
            if prev_sum != total_parts:
                self._pending.pop(msg_id, None)
                raise FeishuWSError("飞书分片消息 sum 前后不一致。")
        prev_chunk = slots[part_seq]
        new_size = size - (len(prev_chunk) if prev_chunk is not None else 0) + len(frame.payload)
        if new_size > self._max_bytes:
            self._pending.pop(msg_id, None)
            raise FeishuWSError("飞书分片重组载荷超过上限。")
        slots[part_seq] = frame.payload
        if any(item is None for item in slots):
            self._pending[msg_id] = (now, total_parts, slots, new_size)
            self._pending.move_to_end(msg_id)
            return None
        self._pending.pop(msg_id, None)
        return b"".join(item for item in slots if item is not None)
