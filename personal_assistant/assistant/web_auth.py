"""纯标准库本地 Web 鉴权原语：10 分钟一次性登录票据（SHA-256 落盘）与 HttpOnly HMAC Cookie 会话。"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import ModuleType

from personal_assistant.shared.primitives import (
    atomic_write_text,
    ensure_private_dir,
    normalize_unfollowed_path,
    reject_symlink,
    require_positive_int,
)

_FCNTL: ModuleType | None
try:
    import fcntl as _fcntl_mod

    _FCNTL = _fcntl_mod
except ImportError:  # pragma: no cover
    _FCNTL = None

SESSION_COOKIE_NAME = "my_helper_session"
DEFAULT_TICKET_TTL_SECONDS = 600
DEFAULT_SESSION_TTL_SECONDS = 30 * 86400
MAX_ACTIVE_TICKETS = 32
_SESSION_MAC_DOMAIN = "my_helper_session:v1:"
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

__all__ = [
    "DEFAULT_SESSION_TTL_SECONDS",
    "DEFAULT_TICKET_TTL_SECONDS",
    "MAX_ACTIVE_TICKETS",
    "SESSION_COOKIE_NAME",
    "WebAuthStore",
    "format_clear_cookie_header",
    "format_set_cookie_header",
    "verify_bearer_header",
]


# 格式化下发会话的 Set-Cookie 响应头（强制 HttpOnly、SameSite=Lax 与根路径）
def format_set_cookie_header(session_token: str, *, max_age: int | None = None) -> str:
    clean = str(session_token or "").strip()
    if not clean or any(ch in clean for ch in ";\r\n ") or any(ord(ch) < 32 for ch in clean):
        raise ValueError("非法的会话 Cookie 令牌格式。")
    parts = [f"{SESSION_COOKIE_NAME}={clean}", "HttpOnly", "SameSite=Lax", "Path=/"]
    if max_age is not None:
        if isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0:
            raise ValueError("max_age 必须是非负整数。")
        parts.append(f"Max-Age={max_age}")
    return "; ".join(parts)


# 格式化退出登录清除会话的 Set-Cookie 响应头（立即将 Max-Age 置零）
def format_clear_cookie_header() -> str:
    return f"{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"


# 恒定时间校验单个 Authorization: Bearer <token> 请求头是否匹配任意合法令牌集合
def verify_bearer_header(auth_header: str, expected_tokens: Sequence[str]) -> bool:
    if not isinstance(auth_header, str):
        return False
    scheme, sep, token_val = auth_header.strip().partition(" ")
    if not sep or scheme.lower() != "bearer":
        return False
    provided = token_val.strip()
    if not provided:
        return False
    candidates = [tok.strip() for tok in expected_tokens if isinstance(tok, str) and tok.strip()]
    if not candidates:
        return False
    provided_bytes = provided.encode("utf-8", errors="surrogateescape")
    matched = False
    for expected in candidates:
        expected_bytes = expected.encode("utf-8", errors="surrogateescape")
        if hmac.compare_digest(provided_bytes, expected_bytes):
            matched = True
    return matched


# 校验单个 SHA-256 十六进制摘要格式合法性（精确 64 位十六进制字符）
def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


# 纯标准库 Web 一次性登录票据与 HMAC Cookie 会话存储（线程安全 + 跨进程目录文件锁 + 防符号链接 + 0600 原子写盘）
class WebAuthStore:
    # 绑定数据根目录与票据/会话有效期（启动期绝不提前写盘，构造即拒绝符号链接数据目录）
    def __init__(
        self,
        data_root: Path | str,
        *,
        ticket_ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
        session_ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        raw_root = normalize_unfollowed_path(data_root)
        reject_symlink(raw_root, "数据目录")
        self._raw_data_root = raw_root
        self.data_root = raw_root.resolve(strict=False)
        self.state_dir = self.data_root / "state"
        self.token_path = self.state_dir / "web_auth.token"
        self.tickets_path = self.state_dir / "web_tickets.json"
        self.ticket_ttl_seconds = require_positive_int(ticket_ttl_seconds, "ticket_ttl_seconds")
        self.session_ttl_seconds = require_positive_int(session_ttl_seconds, "session_ttl_seconds")
        self._now_fn = now_fn if now_fn is not None else time.time
        self._lock = threading.Lock()
        self._cached_secret: tuple[tuple[int, int, int, int], str] | None = None

    # 校验数据目录、state 目录与目标鉴权文件均非符号链接（先于 exists 检测，同时拦截悬空软链）
    def _assert_safe_paths(self, *targets: Path) -> None:
        reject_symlink(self._raw_data_root, "数据目录")
        reject_symlink(self.state_dir, "状态目录")
        if self.state_dir.exists() and not self.state_dir.is_dir():
            raise ValueError(f"状态目录不是有效目录：{self.state_dir}")
        for target in targets:
            reject_symlink(target, "鉴权文件")
            if target.exists() and not target.is_file():
                raise ValueError(f"鉴权文件不是普通文件：{target}")

    # 持有进程内互斥锁并在 POSIX 上加目录级 flock 跨进程排他锁（保障 --login-url 与运行中服务端并发安全）
    @contextlib.contextmanager
    def _acquire_state_lock(self, *, create_dir: bool) -> Iterator[None]:
        with self._lock:
            self._assert_safe_paths(self.token_path, self.tickets_path)
            if create_dir:
                ensure_private_dir(self.state_dir, mode=0o700, label="状态目录")
                self._assert_safe_paths(self.token_path, self.tickets_path)
            dir_fd: int | None = None
            try:
                if _FCNTL is not None and self.state_dir.is_dir():
                    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                    dir_fd = os.open(self.state_dir, open_flags)
                    _FCNTL.flock(dir_fd, _FCNTL.LOCK_EX)
                yield
            finally:
                if dir_fd is not None:
                    try:
                        if _FCNTL is not None:
                            _FCNTL.flock(dir_fd, _FCNTL.LOCK_UN)
                    finally:
                        os.close(dir_fd)

    # 读取已存在的磁盘主密钥（不存在时返回 None 且绝不写盘；基于 stat 校验防缓存陈旧，空文件直接 fail-loud）
    def _read_existing_secret_locked(self) -> str | None:
        self._assert_safe_paths(self.token_path)
        if not self.token_path.exists():
            self._cached_secret = None
            return None
        try:
            st = self.token_path.stat()
            stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
            if self._cached_secret is not None and self._cached_secret[0] == stamp:
                return self._cached_secret[1]
            raw = self.token_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"无法读取主鉴权密钥（{self.token_path}）：{exc}") from exc
        if not raw:
            self._cached_secret = None
            raise ValueError(f"主鉴权密钥文件为空或损坏：{self.token_path}")
        self._cached_secret = (stamp, raw)
        return raw

    # 在锁内加载或原子创建（0600）32 字节随机主密钥，返回主密钥明文
    def _ensure_secret_locked(self) -> str:
        existing = self._read_existing_secret_locked()
        if existing is not None:
            return existing
        ensure_private_dir(self.state_dir, mode=0o700, label="状态目录")
        self._assert_safe_paths(self.token_path)
        secret = secrets.token_urlsafe(32)
        atomic_write_text(self.token_path, f"{secret}\n", mode=0o600)
        st = self.token_path.stat()
        self._cached_secret = ((st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size), secret)
        return secret

    # 在锁内从磁盘读取并严格校验活跃票据哈希表（不存在返回空表，JSON 或结构损坏立即 fail-loud）
    def _load_tickets_locked(self) -> list[tuple[str, float]]:
        self._assert_safe_paths(self.tickets_path)
        if not self.tickets_path.exists():
            return []
        try:
            decoded = json.loads(self.tickets_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"登录票据文件损坏（{self.tickets_path}）：{exc}") from exc
        if not isinstance(decoded, dict) or not isinstance(decoded.get("tickets"), list):
            raise ValueError(f"登录票据文件格式损坏（{self.tickets_path}）：缺少 tickets 数组。")
        entries: list[tuple[str, float]] = []
        for item in decoded["tickets"]:
            if not isinstance(item, dict):
                raise ValueError(f"登录票据条目损坏（{self.tickets_path}）。")
            digest = item.get("hash")
            expires_at = item.get("expires_at")
            if (
                not _is_sha256_hex(digest)
                or isinstance(expires_at, bool)
                or not isinstance(expires_at, (int, float))
                or not math.isfinite(expires_at)
            ):
                raise ValueError(f"登录票据字段损坏（{self.tickets_path}）。")
            entries.append((str(digest).lower(), float(expires_at)))
        return entries

    # 在锁内将票据哈希表以 0600 权限原子落盘（绝不写入明文票据）
    def _save_tickets_locked(self, entries: Sequence[tuple[str, float]]) -> None:
        self._assert_safe_paths(self.tickets_path)
        payload = {
            "version": 1,
            "tickets": [{"hash": digest, "expires_at": exp} for digest, exp in entries],
        }
        atomic_write_text(
            self.tickets_path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            mode=0o600,
        )

    # 使用主密钥对指定过期 Unix 时间戳计算 HMAC-SHA256 十六进制签名
    @staticmethod
    def _sign_session(secret: str, exp_unix: int) -> str:
        msg = f"{_SESSION_MAC_DOMAIN}{exp_unix}".encode("ascii")
        return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()

    # 签发一张一次性随机登录票据（默认 10 分钟）：仅将 SHA-256 摘要落盘（0600）、清理过期票据并按上限截断
    def issue_ticket(self, ttl_seconds: int | None = None) -> str:
        ttl = (
            self.ticket_ttl_seconds
            if ttl_seconds is None
            else require_positive_int(ttl_seconds, "ttl_seconds")
        )
        raw_ticket = secrets.token_urlsafe(32)
        digest = hashlib.sha256(raw_ticket.encode("utf-8")).hexdigest()
        with self._acquire_state_lock(create_dir=True):
            now = float(self._now_fn())
            active = [(h, exp) for h, exp in self._load_tickets_locked() if exp > now]
            self._ensure_secret_locked()
            active.append((digest, now + ttl))
            if len(active) > MAX_ACTIVE_TICKETS:
                active = active[-MAX_ACTIVE_TICKETS:]
            self._save_tickets_locked(active)
        return raw_ticket

    # 一次性原子兑换登录票据：核验未过期 SHA-256 摘要后立即从磁盘移除防重放，签发 <exp>.<hex_mac> 会话令牌
    def redeem_ticket(self, raw_ticket: str) -> str | None:
        if not isinstance(raw_ticket, str):
            return None
        clean = raw_ticket.strip()
        if not clean:
            return None
        digest = hashlib.sha256(clean.encode("utf-8", errors="surrogateescape")).hexdigest()
        with self._acquire_state_lock(create_dir=False):
            if not self.tickets_path.exists():
                return None
            now = float(self._now_fn())
            stored = self._load_tickets_locked()
            remaining: list[tuple[str, float]] = []
            matched = False
            for entry_hash, exp in stored:
                if exp <= now:
                    continue
                if not matched and hmac.compare_digest(entry_hash, digest):
                    matched = True
                    continue
                remaining.append((entry_hash, exp))
            if not matched:
                if len(remaining) != len(stored):
                    self._save_tickets_locked(remaining)
                return None
            secret = self._ensure_secret_locked()
            self._save_tickets_locked(remaining)
            exp_unix = int(now) + self.session_ttl_seconds
            mac = self._sign_session(secret, exp_unix)
            return f"{exp_unix}.{mac}"

    # 校验单条会话令牌的格式、有效期与 HMAC-SHA256 签名
    def _verify_session_token(self, raw_token: str, secret: str, now: float) -> bool:
        clean = raw_token.strip()
        if len(clean) >= 2 and clean[0] == '"' and clean[-1] == '"':
            clean = clean[1:-1].strip()
        exp_str, sep, mac_hex = clean.partition(".")
        if (
            not sep
            or "." in mac_hex
            or not exp_str
            or len(exp_str) > 18
            or not exp_str.isascii()
            or not exp_str.isdigit()
            or not _is_sha256_hex(mac_hex)
        ):
            return False
        exp_unix = int(exp_str)
        if now >= exp_unix:
            return False
        expected_mac = self._sign_session(secret, exp_unix)
        return hmac.compare_digest(mac_hex.lower(), expected_mac)

    # 解析 Cookie 请求头中的 my_helper_session 并按主密钥恒定时间校验 HMAC 签名与有效期
    def verify_session_cookie(self, cookie_header: str) -> bool:
        with self._lock:
            secret = self._read_existing_secret_locked()
        if secret is None or not isinstance(cookie_header, str) or not cookie_header.strip():
            return False
        now = float(self._now_fn())
        for part in cookie_header.split(";"):
            name, sep, value = part.partition("=")
            if sep and name.strip() == SESSION_COOKIE_NAME:
                if self._verify_session_token(value, secret, now):
                    return True
        return False

    # 恒定时间校验 Authorization: Bearer 请求头（支持主密钥及可选显式覆盖令牌）
    def verify_bearer(self, auth_header: str, *, extra_token: str | None = None) -> bool:
        with self._lock:
            secret = self._read_existing_secret_locked()
        candidates: list[str] = []
        if secret is not None:
            candidates.append(secret)
        if isinstance(extra_token, str) and extra_token.strip():
            candidates.append(extra_token.strip())
        return verify_bearer_header(auth_header, candidates)

    # 签发一次性登录票据并拼装 Akashic 风格 #t= 一次性登录链接（片段不发送给服务端也不落访问日志）
    def build_login_url(self, base_url: str, *, ttl_seconds: int | None = None) -> str:
        clean_base = str(base_url or "").strip().rstrip("/")
        lower = clean_base.lower()
        if (
            not clean_base
            or not (lower.startswith("http://") or lower.startswith("https://"))
            or any(ch.isspace() or ord(ch) < 32 for ch in clean_base)
        ):
            raise ValueError(f"非法的 base_url：{base_url!r}")
        ticket = self.issue_ticket(ttl_seconds=ttl_seconds)
        return f"{clean_base}/#t={ticket}"
