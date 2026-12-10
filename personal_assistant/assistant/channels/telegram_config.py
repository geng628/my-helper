"""Telegram 通道持久化配置存储、凭据防转发守卫与脱敏助手（零旧线程/urllib 客户端依赖）。"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.assistant.watchman import (
    DEFAULT_DAILY_REVIEW_TIME,
    DEFAULT_MAX_WAKES_PER_DAY,
    DEFAULT_WATCH_INTERVAL_SECONDS,
    WatchmanPolicy,
)
from personal_assistant.shared.primitives import (
    atomic_write_text,
    ensure_private_dir,
    reject_symlink,
    require_non_negative_float,
)

DEFAULT_TELEGRAM_API_BASE = "https://api.telegram.org"

_CHAT_ID_RE = re.compile(r"-?\d+", re.ASCII)
_BOT_PATH_TOKEN_RE = re.compile(r"(/bot)[^\s/?#]+")
_TELEGRAM_TOKEN_RE = re.compile(r"\b\d{5,}(?::|%3[aA])[A-Za-z0-9_-]{12,}\b")
_URL_USERINFO_AT_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^\s/?#]+)@([^\s/?#@]+)")

__all__ = [
    "DEFAULT_TELEGRAM_API_BASE",
    "TelegramStoredConfig",
    "load_telegram_config",
    "redact_telegram_secrets",
    "redact_telegram_token",
    "resolve_telegram_connection_params",
    "save_telegram_config",
]


# 从代理或反代 URL 中提取原始与 URL 解码双形态密码列表（容错畸形 URL 与含 @ 密码，绝不抛错）
def _extract_url_secrets(*urls: str) -> tuple[str, ...]:
    secrets_list: list[str] = []
    for url_val in urls:
        clean = str(url_val or "").strip()
        if not clean:
            continue
        raw_pw = ""
        try:
            parsed_url = urlparse(clean)
            raw_pw = parsed_url.password or ""
        except ValueError:
            raw_pw = ""
        # 兼容密码自身包含未转义 '@' 的代理 URL（如 http://user:p@ss@127.0.0.1:7890）
        if not raw_pw and "://" in clean:
            match = _URL_USERINFO_AT_RE.search(clean)
            if match is not None:
                userinfo = match.group(2)
                if ":" in userinfo:
                    raw_pw = userinfo.split(":", 1)[1]
        if raw_pw:
            for candidate in (raw_pw, unquote(raw_pw)):
                if candidate and candidate not in secrets_list:
                    secrets_list.append(candidate)
    return tuple(secrets_list)


# 脱敏文本中的 bot_token（含 URL 编码与 /bot<token>）、含 @ 密码的 URL 账密及模型 API 密钥
def redact_telegram_token(text: str, bot_token: str = "") -> str:
    masked = _URL_USERINFO_AT_RE.sub(r"\1***@\3", text)
    masked = redact_error_tokens(masked)
    masked = _BOT_PATH_TOKEN_RE.sub(r"\1***", masked)
    masked = _TELEGRAM_TOKEN_RE.sub("***", masked)
    if bot_token:
        masked = masked.replace(bot_token, "***")
        encoded = quote(bot_token, safe="")
        if encoded and encoded != bot_token:
            masked = masked.replace(encoded, "***")
    return masked


# 单源全链路脱敏 bot_token 与代理/反代 URL 内嵌原始及解码双形态凭据
def redact_telegram_secrets(
    text: str,
    *,
    bot_token: str = "",
    proxy_url: str = "",
    api_base: str = "",
    extra_secrets: tuple[str, ...] = (),
) -> str:
    masked = redact_telegram_token(text, bot_token)
    all_secrets = extra_secrets or _extract_url_secrets(proxy_url, api_base)
    for secret in all_secrets:
        masked = masked.replace(secret, "***")
        enc = quote(secret, safe="")
        if enc and enc != secret:
            masked = masked.replace(enc, "***")
    return masked


# 校验 Telegram Bot API 基地址协议并规范化去除尾部斜杠（报错前脱敏内嵌凭据）
def _validate_api_base(api_base: str) -> str:
    clean = str(api_base or "").strip().rstrip("/")
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        safe_val = redact_telegram_token(str(api_base or ""))
        raise ValueError(f"非法的 api_base 地址（必须为 http/https URL）：{safe_val!r}")
    return clean


# 校验可选代理地址：空串表示直连，非空仅允许 http/https 代理（明确拦截 SOCKS 并脱敏含 @ 密码）
def _validate_proxy_url(proxy_url: str) -> str:
    clean = str(proxy_url or "").strip()
    if not clean:
        return ""
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    safe_val = redact_telegram_token(clean)
    if scheme.startswith("socks"):
        raise ValueError(
            f"当前不直接支持 SOCKS 代理（{safe_val!r}）；"
            "请在代理软件中开启 HTTP 混合端口（如 http://127.0.0.1:7890）并配置 TELEGRAM_PROXY。"
        )
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"非法的代理地址（仅支持 http:// 或 https://）：{safe_val!r}")
    return clean


# 校验 JSON 字典中的字符串字段类型（拒绝非字符串与隐式强转）
def _require_str_field(raw: dict[str, object], key: str, *, default: str | None = None) -> str:
    if key not in raw:
        if default is not None:
            return default
        raise ValueError(f"Telegram 配置缺少必填字段：{key}")
    val = raw[key]
    if not isinstance(val, str):
        raise ValueError(f"Telegram 配置字段 {key} 必须是字符串。")
    return val


# 校验 JSON 字典中的布尔字段类型
def _require_bool_field(raw: dict[str, object], key: str, *, default: bool) -> bool:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ValueError(f"Telegram 配置字段 {key} 必须是布尔值。")
    return val


# 校验 JSON 字典中的整数字段类型（显式拒绝 bool）
def _require_int_field(raw: dict[str, object], key: str, *, default: int) -> int:
    if key not in raw:
        return default
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Telegram 配置字段 {key} 必须是整数。")
    return val


# 校验 JSON 字典中的数字字段类型（显式拒绝 bool）
def _require_float_field(raw: dict[str, object], key: str, *, default: float) -> float:
    if key not in raw:
        return default
    return require_non_negative_float(raw[key], key)


# 单源校验并合并 Telegram 连接参数：留空 bot_token 时禁止变更 api_base/proxy_url，变更 api_base 时禁止隐式复用代理凭据
def resolve_telegram_connection_params(
    saved: TelegramStoredConfig | None,
    *,
    bot_token: str = "",
    proxy_url: str | None = None,
    api_base: str = "",
) -> tuple[str, str, str]:
    raw_token = str(bot_token or "").strip()
    raw_api = str(api_base or "").strip().rstrip("/")
    saved_api = saved.api_base.rstrip("/") if saved is not None else ""
    saved_proxy = saved.proxy_url.strip() if saved is not None else ""
    explicit_proxy = proxy_url.strip() if proxy_url is not None else None

    api_changed = bool(saved is not None and raw_api and raw_api != saved_api)
    proxy_changed = bool(saved is not None and explicit_proxy is not None and explicit_proxy != saved_proxy)

    if not raw_token and saved is not None and saved.bot_token:
        if api_changed:
            raise ValueError("修改 api_base 时必须重新填写 bot_token，禁止将已保存的令牌转发至新地址。")
        if proxy_changed:
            raise ValueError("修改 proxy_url 时必须重新填写 bot_token，禁止将已保存的令牌经变更后的代理路径发送。")

    if api_changed and explicit_proxy is None and saved_proxy:
        raise ValueError("修改 api_base 时必须显式指定 proxy_url（或置空直连），禁止自动复用已保存的代理凭据。")

    effective_token = raw_token or (saved.bot_token if saved is not None else "")
    effective_proxy = explicit_proxy if explicit_proxy is not None else saved_proxy
    effective_api = raw_api or (saved_api or DEFAULT_TELEGRAM_API_BASE)
    return effective_token, effective_proxy, effective_api


# 持久化 Telegram 通道与主动守护配置（严格自包含校验、脱敏视图与 0600 原子落盘）
@dataclass(frozen=True)
class TelegramStoredConfig:
    bot_token: str
    allowed_chat_id: str
    proxy_url: str = ""
    api_base: str = DEFAULT_TELEGRAM_API_BASE
    enabled: bool = True
    poll_timeout: int = 30
    scheduler_interval: float = 5.0
    watch_interval: float = DEFAULT_WATCH_INTERVAL_SECONDS
    watch_max_wakes: int = DEFAULT_MAX_WAKES_PER_DAY
    daily_review_time: str = DEFAULT_DAILY_REVIEW_TIME
    enable_watch_probes: bool = False

    # 严格校验全部字段类型、凭据合法性、URL 协议与值班策略参数并规范化取值
    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled 必须是布尔值。")
        if not isinstance(self.enable_watch_probes, bool):
            raise ValueError("enable_watch_probes 必须是布尔值。")
        if not isinstance(self.bot_token, str):
            raise ValueError("bot_token 必须是字符串。")
        if not isinstance(self.allowed_chat_id, str):
            raise ValueError("allowed_chat_id 必须是字符串。")
        if not isinstance(self.proxy_url, str):
            raise ValueError("proxy_url 必须是字符串。")
        if not isinstance(self.api_base, str):
            raise ValueError("api_base 必须是字符串。")
        if not isinstance(self.daily_review_time, str):
            raise ValueError("daily_review_time 必须是字符串。")

        clean_token = self.bot_token.strip()
        clean_allowed = self.allowed_chat_id.strip()
        if self.enabled:
            if not clean_token:
                raise ValueError("缺少 TELEGRAM_BOT_TOKEN，无法配置 Telegram 通道。")
            if not clean_allowed or not _CHAT_ID_RE.fullmatch(clean_allowed):
                raise ValueError(
                    f"TELEGRAM_ALLOWED_CHAT_ID 必须是有效的 Telegram 数字会话 ID：{self.allowed_chat_id!r}"
                )
        elif clean_allowed and not _CHAT_ID_RE.fullmatch(clean_allowed):
            raise ValueError(
                f"TELEGRAM_ALLOWED_CHAT_ID 必须是有效的 Telegram 数字会话 ID：{self.allowed_chat_id!r}"
            )
        if isinstance(self.poll_timeout, bool) or not isinstance(self.poll_timeout, int) or self.poll_timeout < 0:
            raise ValueError("poll_timeout 必须是非负整数。")

        clean_api = _validate_api_base(self.api_base)
        clean_proxy = _validate_proxy_url(self.proxy_url)
        sched_interval = require_non_negative_float(self.scheduler_interval, "scheduler_interval")
        if sched_interval <= 0.0:
            raise ValueError("scheduler_interval 必须大于 0。")
        watch_interval = require_non_negative_float(self.watch_interval, "watch_interval")
        watch_policy = WatchmanPolicy(
            max_wakes_per_day=self.watch_max_wakes,
            daily_review_time=self.daily_review_time,
        )

        object.__setattr__(self, "bot_token", clean_token)
        object.__setattr__(self, "allowed_chat_id", clean_allowed)
        object.__setattr__(self, "api_base", clean_api)
        object.__setattr__(self, "proxy_url", clean_proxy)
        object.__setattr__(self, "scheduler_interval", sched_interval)
        object.__setattr__(self, "watch_interval", watch_interval)
        object.__setattr__(self, "daily_review_time", watch_policy.daily_review_time)

    # 返回本配置对应的规范化内部会话标识（未配置 allowed_chat_id 时返回空串，避免拼出裸 telegram: 前缀）
    @property
    def chat_id(self) -> str:
        return f"telegram:{self.allowed_chat_id}" if self.allowed_chat_id else ""

    # 提取当前配置包含的所有非空敏感凭据字符串，供 EventBus.SecretRedactor 动态注册脱敏
    def secret_values(self) -> tuple[str, ...]:
        secrets_out: list[str] = [self.bot_token] if self.bot_token else []
        for extra in _extract_url_secrets(self.proxy_url, self.api_base):
            if extra not in secrets_out:
                secrets_out.append(extra)
        return tuple(secrets_out)

    # 转换为 WatchmanEngine 消费的 WatchmanPolicy
    def to_watch_policy(self) -> WatchmanPolicy:
        return WatchmanPolicy(
            max_wakes_per_day=self.watch_max_wakes,
            daily_review_time=self.daily_review_time,
        )

    # 序列化为持久化 JSON 字典（仅供 0600 落盘使用）
    def to_dict(self) -> dict[str, object]:
        return {
            "bot_token": self.bot_token,
            "allowed_chat_id": self.allowed_chat_id,
            "proxy_url": self.proxy_url,
            "api_base": self.api_base,
            "enabled": self.enabled,
            "poll_timeout": self.poll_timeout,
            "scheduler_interval": self.scheduler_interval,
            "watch_interval": self.watch_interval,
            "watch_max_wakes": self.watch_max_wakes,
            "daily_review_time": self.daily_review_time,
            "enable_watch_probes": self.enable_watch_probes,
        }

    # 返回全链路脱敏的非机密视图（绝不暴露 bot_token 与代理/反代 URL 账密）
    def redacted_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "token_configured": bool(self.bot_token),
            "allowed_chat_id": self.allowed_chat_id,
            "api_base": redact_telegram_token(self.api_base, self.bot_token),
            "proxy_url": redact_telegram_token(self.proxy_url, self.bot_token),
            "proxy_configured": bool(self.proxy_url),
            "poll_timeout": self.poll_timeout,
            "scheduler_interval": self.scheduler_interval,
            "watch_interval": self.watch_interval,
            "watch_max_wakes": self.watch_max_wakes,
            "daily_review_time": self.daily_review_time,
            "enable_watch_probes": self.enable_watch_probes,
        }

    # 从 JSON 对象严格反序列化并校验 TelegramStoredConfig（缺必填项或类型异常直接 fail-loud）
    @classmethod
    def from_dict(cls, raw: object) -> TelegramStoredConfig:
        if not isinstance(raw, dict):
            raise ValueError("Telegram 配置文件根节点必须是 JSON 对象。")
        return cls(
            bot_token=_require_str_field(raw, "bot_token"),
            allowed_chat_id=_require_str_field(raw, "allowed_chat_id"),
            proxy_url=_require_str_field(raw, "proxy_url", default=""),
            api_base=_require_str_field(raw, "api_base", default=DEFAULT_TELEGRAM_API_BASE),
            enabled=_require_bool_field(raw, "enabled", default=True),
            poll_timeout=_require_int_field(raw, "poll_timeout", default=30),
            scheduler_interval=_require_float_field(raw, "scheduler_interval", default=5.0),
            watch_interval=_require_float_field(
                raw, "watch_interval", default=DEFAULT_WATCH_INTERVAL_SECONDS
            ),
            watch_max_wakes=_require_int_field(
                raw, "watch_max_wakes", default=DEFAULT_MAX_WAKES_PER_DAY
            ),
            daily_review_time=_require_str_field(
                raw, "daily_review_time", default=DEFAULT_DAILY_REVIEW_TIME
            ),
            enable_watch_probes=_require_bool_field(raw, "enable_watch_probes", default=False),
        )

    # 从环境变量组装配置（用于未落盘 telegram.json 时的环境回退，代理兼容大小写 HTTPS_PROXY / HTTP_PROXY）
    @classmethod
    def from_env(cls) -> TelegramStoredConfig:
        resolved_proxy = (
            os.getenv("TELEGRAM_PROXY", "").strip()
            or os.getenv("HTTPS_PROXY", "").strip()
            or os.getenv("https_proxy", "").strip()
            or os.getenv("HTTP_PROXY", "").strip()
            or os.getenv("http_proxy", "").strip()
        )
        return cls(
            bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            allowed_chat_id=os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "").strip(),
            proxy_url=resolved_proxy,
            api_base=os.getenv("TELEGRAM_API_BASE", "").strip() or DEFAULT_TELEGRAM_API_BASE,
            enabled=True,
        )


# 从指定路径加载 telegram.json：文件不存在返回 None；损坏 JSON、非法字段或符号链接直接 fail-loud 抛 ValueError
def load_telegram_config(path: Path) -> TelegramStoredConfig | None:
    target = Path(os.path.abspath(Path(path)))
    reject_symlink(target.parent, "用户配置目录")
    reject_symlink(target, "Telegram 配置文件")
    if not target.exists():
        return None
    if not target.is_file():
        raise ValueError(f"Telegram 配置文件不是普通文件：{target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Telegram 配置文件损坏（{target}）：{exc}") from exc
    return TelegramStoredConfig.from_dict(raw)


# 校验防软链后以 0700 目录与 0600 文件权限原子落盘 telegram.json
def save_telegram_config(path: Path, cfg: TelegramStoredConfig) -> None:
    if not isinstance(cfg, TelegramStoredConfig):
        raise TypeError("cfg 必须是 TelegramStoredConfig 实例。")
    target = Path(os.path.abspath(Path(path)))
    ensure_private_dir(target.parent, mode=0o700, label="用户配置目录")
    reject_symlink(target, "Telegram 配置文件")
    atomic_write_text(
        target,
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
        mode=0o600,
    )
