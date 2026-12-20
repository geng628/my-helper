"""飞书长连接通道持久化配置存储、字段校验与凭据全链路脱敏助手。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlparse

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

DEFAULT_FEISHU_DOMAIN = "https://open.feishu.cn"

_OPEN_ID_RE = re.compile(r"[A-Za-z0-9_-]{4,128}", re.ASCII)
_FEISHU_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])([tu])-[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])")
_QUERY_SECRET_RE = re.compile(r"([?&](?:ticket|access_key|token|secret|signature)=)[^&\s'\"]+", re.IGNORECASE)

__all__ = [
    "DEFAULT_FEISHU_DOMAIN",
    "FeishuStoredConfig",
    "load_feishu_config",
    "redact_feishu_secrets",
    "save_feishu_config",
    "validate_feishu_domain",
]


# 脱敏文本中的飞书 app_secret（含 URL 编码）、缓存令牌、WS ticket 参数与通用模型密钥
def redact_feishu_secrets(text: str, *, app_secret: str = "", access_token: str = "") -> str:
    masked = redact_error_tokens(str(text))
    masked = _FEISHU_TOKEN_RE.sub(r"\1-***", masked)
    masked = _QUERY_SECRET_RE.sub(r"\1***", masked)
    for raw in (app_secret, access_token):
        clean_secret = str(raw or "").strip()
        if clean_secret:
            masked = masked.replace(clean_secret, "***")
            encoded = quote(clean_secret, safe="")
            if encoded and encoded != clean_secret:
                masked = masked.replace(encoded, "***")
    return masked


# 校验飞书开放平台域名 Origin（强制 https:// 且禁止控制字符、路径、查询参数或内嵌凭据）
def validate_feishu_domain(domain: str) -> str:
    clean = str(domain or "").strip().rstrip("/")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in clean):
        raise ValueError(f"非法的飞书 domain（禁止空白或控制字符）：{redact_feishu_secrets(clean)!r}")
    parsed = urlparse(clean)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        safe = redact_feishu_secrets(clean)
        raise ValueError(f"非法的飞书 domain（必须为纯净 https:// Origin）：{safe!r}")
    return f"https://{parsed.netloc}"


# 校验飞书 JSON 配置中的字符串字段类型
def _require_str(raw: dict[str, object], key: str, *, default: str | None = None) -> str:
    if key not in raw:
        if default is not None:
            return default
        raise ValueError(f"飞书配置缺少必填字段：{key}")
    val = raw[key]
    if not isinstance(val, str):
        raise ValueError(f"飞书配置字段 {key} 必须是字符串。")
    return val


# 校验飞书 JSON 配置中的布尔字段类型
def _require_bool(raw: dict[str, object], key: str, *, default: bool) -> bool:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ValueError(f"飞书配置字段 {key} 必须是布尔值。")
    return val


# 校验飞书 JSON 配置中的整数字段类型（拒绝 bool）
def _require_int(raw: dict[str, object], key: str, *, default: int) -> int:
    if key not in raw:
        return default
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"飞书配置字段 {key} 必须是整数。")
    return val


# 校验飞书 JSON 配置中的非负浮点字段类型（拒绝 bool 与 NaN/Inf）
def _require_float(raw: dict[str, object], key: str, *, default: float) -> float:
    if key not in raw:
        return default
    return require_non_negative_float(raw[key], f"飞书配置字段 {key}")


# 飞书自建应用长连接通道持久化配置（单人白名单 + 可选主动值班策略参数）
@dataclass(frozen=True, slots=True)
class FeishuStoredConfig:
    app_id: str
    app_secret: str
    allowed_open_id: str = ""
    domain: str = DEFAULT_FEISHU_DOMAIN
    enabled: bool = True
    scheduler_interval: float = 5.0
    watch_interval: float = DEFAULT_WATCH_INTERVAL_SECONDS
    watch_max_wakes: int = DEFAULT_MAX_WAKES_PER_DAY
    daily_review_time: str = DEFAULT_DAILY_REVIEW_TIME
    enable_watch_probes: bool = False

    # 构造后统一校验应用凭据、白名单 open_id、域名及值班调度参数
    def __post_init__(self) -> None:
        clean_app_id = str(self.app_id or "").strip()
        clean_secret = str(self.app_secret or "").strip()
        clean_open_id = str(self.allowed_open_id or "").strip()
        if not clean_app_id:
            raise ValueError("飞书 app_id 不能为空。")
        if not clean_secret:
            raise ValueError("飞书 app_secret 不能为空。")
        if clean_open_id and not _OPEN_ID_RE.fullmatch(clean_open_id):
            raise ValueError(f"非法的飞书 allowed_open_id：{clean_open_id!r}")
        normalized_domain = validate_feishu_domain(self.domain)
        sched_iv = require_non_negative_float(self.scheduler_interval, "scheduler_interval")
        if sched_iv <= 0.0:
            raise ValueError("scheduler_interval 必须大于 0。")
        watch_iv = require_non_negative_float(self.watch_interval, "watch_interval")
        if isinstance(self.watch_max_wakes, bool) or not isinstance(self.watch_max_wakes, int):
            raise ValueError("watch_max_wakes 必须是整数。")
        policy = WatchmanPolicy(
            max_wakes_per_day=self.watch_max_wakes,
            daily_review_time=self.daily_review_time,
        )
        object.__setattr__(self, "app_id", clean_app_id)
        object.__setattr__(self, "app_secret", clean_secret)
        object.__setattr__(self, "allowed_open_id", clean_open_id)
        object.__setattr__(self, "domain", normalized_domain)
        object.__setattr__(self, "scheduler_interval", sched_iv)
        object.__setattr__(self, "watch_interval", watch_iv)
        object.__setattr__(self, "watch_max_wakes", policy.max_wakes_per_day)
        object.__setattr__(self, "daily_review_time", policy.daily_review_time)
        object.__setattr__(self, "enable_watch_probes", bool(self.enable_watch_probes))

    # 返回绑定后的规范化会话 ID（未绑定 allowed_open_id 时返回空串）
    @property
    def chat_id(self) -> str:
        return f"feishu:{self.allowed_open_id}" if self.allowed_open_id else ""

    # 导出可安全落盘的完整配置字典（仅限 0600 文件）
    def to_dict(self) -> dict[str, object]:
        return {
            "app_id": self.app_id,
            "app_secret": self.app_secret,
            "allowed_open_id": self.allowed_open_id,
            "domain": self.domain,
            "enabled": self.enabled,
            "scheduler_interval": self.scheduler_interval,
            "watch_interval": self.watch_interval,
            "watch_max_wakes": self.watch_max_wakes,
            "daily_review_time": self.daily_review_time,
            "enable_watch_probes": self.enable_watch_probes,
        }

    # 导出绝不含 app_secret 的脱敏配置快照，供状态接口与日志展示
    def redacted_dict(self) -> dict[str, object]:
        return {
            "app_id": self.app_id,
            "secret_configured": bool(self.app_secret),
            "allowed_open_id": self.allowed_open_id,
            "primary_chat_id": self.chat_id,
            "domain": self.domain,
            "enabled": self.enabled,
            "scheduler_interval": self.scheduler_interval,
            "watch_interval": self.watch_interval,
            "watch_max_wakes": self.watch_max_wakes,
            "daily_review_time": self.daily_review_time,
            "enable_watch_probes": self.enable_watch_probes,
        }

    # 从已解析的 JSON 字典构建并校验 FeishuStoredConfig
    @classmethod
    def from_dict(cls, raw: object) -> FeishuStoredConfig:
        if not isinstance(raw, dict):
            raise ValueError("飞书配置 JSON 根节点必须是对象。")
        return cls(
            app_id=_require_str(raw, "app_id"),
            app_secret=_require_str(raw, "app_secret"),
            allowed_open_id=_require_str(raw, "allowed_open_id", default=""),
            domain=_require_str(raw, "domain", default=DEFAULT_FEISHU_DOMAIN),
            enabled=_require_bool(raw, "enabled", default=True),
            scheduler_interval=_require_float(raw, "scheduler_interval", default=5.0),
            watch_interval=_require_float(raw, "watch_interval", default=DEFAULT_WATCH_INTERVAL_SECONDS),
            watch_max_wakes=_require_int(raw, "watch_max_wakes", default=DEFAULT_MAX_WAKES_PER_DAY),
            daily_review_time=_require_str(raw, "daily_review_time", default=DEFAULT_DAILY_REVIEW_TIME),
            enable_watch_probes=_require_bool(raw, "enable_watch_probes", default=False),
        )


# 从指定路径加载 feishu.json：不存在返回 None；损坏、非法字段或符号链接直接 fail-loud 抛错
def load_feishu_config(path: Path) -> FeishuStoredConfig | None:
    reject_symlink(path.parent, "配置目录")
    reject_symlink(path, "飞书配置文件")
    if not path.exists():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取飞书配置文件 {path}：{redact_feishu_secrets(str(exc))}") from None
    return FeishuStoredConfig.from_dict(parsed)


# 校验防软链后以 0700 目录与 0600 权限原子保存 feishu.json
def save_feishu_config(path: Path, cfg: FeishuStoredConfig) -> None:
    reject_symlink(path.parent, "配置目录")
    reject_symlink(path, "飞书配置文件")
    ensure_private_dir(path.parent)
    payload = json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, payload, mode=0o600)
