"""Telegram 持久化配置存储、凭据防转发守卫与脱敏助手单元测试。"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from personal_assistant.assistant.channels.telegram_config import (
    DEFAULT_TELEGRAM_API_BASE,
    TelegramStoredConfig,
    load_telegram_config,
    redact_telegram_secrets,
    redact_telegram_token,
    resolve_telegram_connection_params,
    save_telegram_config,
)


# 测试 TelegramStoredConfig 严格校验、规范化、脱敏视图与 0700/0600 原子落盘及防软链守卫
def test_telegram_stored_config_validation_redaction_and_secure_persistence(tmp_path: Path) -> None:
    cfg = TelegramStoredConfig(
        bot_token="123456:SECRET-BOT-TOKEN-XYZ",
        allowed_chat_id="987654321",
        proxy_url="http://alice:superpass@127.0.0.1:7890",
        api_base="https://api.telegram.org/",
        enabled=True,
        poll_timeout=25,
        scheduler_interval=2.5,
        watch_interval=0.0,
        watch_max_wakes=3,
        daily_review_time="9:05",
        enable_watch_probes=False,
    )
    assert cfg.api_base == DEFAULT_TELEGRAM_API_BASE
    assert cfg.daily_review_time == "09:05"
    assert cfg.chat_id == "telegram:987654321"
    assert cfg.to_watch_policy().max_wakes_per_day == 3
    assert cfg.to_watch_policy().daily_review_time == "09:05"
    assert "123456:SECRET-BOT-TOKEN-XYZ" in cfg.secret_values()
    assert "superpass" in cfg.secret_values()

    redacted = cfg.redacted_dict()
    redacted_text = json.dumps(redacted, ensure_ascii=False)
    assert redacted["token_configured"] is True
    assert redacted["proxy_configured"] is True
    assert "123456:SECRET-BOT-TOKEN-XYZ" not in redacted_text
    assert "superpass" not in redacted_text
    assert "alice" not in redacted_text
    assert redacted["proxy_url"] == "http://***@127.0.0.1:7890"

    # 各类非法字段与布尔混用均必须 fail-loud 抛 ValueError
    invalid_cases: tuple[dict[str, object], ...] = (
        {"bot_token": "", "allowed_chat_id": "123"},
        {"bot_token": "1:tok", "allowed_chat_id": "not-a-number"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "api_base": "ftp://bad.host"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "proxy_url": "ftp://bad.proxy"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "poll_timeout": -1},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "poll_timeout": True},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "scheduler_interval": 0.0},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "watch_interval": -1.0},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "watch_max_wakes": -1},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "daily_review_time": "25:99"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "enabled": "yes"},
        {"bot_token": "1:tok", "allowed_chat_id": "123", "enable_watch_probes": 1},
    )
    for bad_kwargs in invalid_cases:
        with pytest.raises(ValueError):
            TelegramStoredConfig(**bad_kwargs)  # type: ignore[arg-type]

    # 含 @ 密码的代理地址在脱敏快照与 SOCKS 报错中均不得泄漏明文或编码片段
    at_cfg = TelegramStoredConfig(
        bot_token="123456:SECRET-BOT-TOKEN-XYZ",
        allowed_chat_id="987654321",
        proxy_url="http://alice:p@ssSECRET@127.0.0.1:7890",
    )
    at_redacted = at_cfg.redacted_dict()
    assert at_redacted["proxy_url"] == "http://***@127.0.0.1:7890"
    assert "ssSECRET" not in json.dumps(at_redacted, ensure_ascii=False)
    assert "p@ssSECRET" in at_cfg.secret_values()

    with pytest.raises(ValueError) as socks_err:
        TelegramStoredConfig(
            bot_token="1:tok",
            allowed_chat_id="123",
            proxy_url="socks5://alice:p@ssTOPSECRET@127.0.0.1:1080",
        )
    assert "TOPSECRET" not in str(socks_err.value)
    assert "alice" not in str(socks_err.value)

    # 持久化：缺省返回 None；保存后 0700 目录 + 0600 文件；往返加载一致
    cfg_dir = tmp_path / "data" / "config"
    cfg_path = cfg_dir / "telegram.json"
    assert load_telegram_config(cfg_path) is None
    save_telegram_config(cfg_path, cfg)
    assert stat.S_IMODE(cfg_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    assert load_telegram_config(cfg_path) == cfg

    # 损坏 JSON / 非对象根 / 非法字段类型 / 目标是目录均 fail-loud 抛 ValueError
    cfg_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        load_telegram_config(cfg_path)
    cfg_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_telegram_config(cfg_path)
    cfg_path.write_text(
        json.dumps({"bot_token": "1:tok", "allowed_chat_id": "123", "enabled": "true"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_telegram_config(cfg_path)
    cfg_path.unlink()

    dir_as_file = cfg_dir / "not_a_file"
    dir_as_file.mkdir()
    with pytest.raises(ValueError, match="普通文件"):
        load_telegram_config(dir_as_file)

    # 严格拦截悬空文件软链与软链目录
    os.symlink(tmp_path / "missing_target.json", cfg_path)
    with pytest.raises(ValueError, match="符号链接"):
        load_telegram_config(cfg_path)
    with pytest.raises(ValueError, match="符号链接"):
        save_telegram_config(cfg_path, cfg)
    cfg_path.unlink()

    sym_dir = tmp_path / "sym_cfg_dir"
    os.symlink(cfg_dir, sym_dir)
    with pytest.raises(ValueError, match="符号链接"):
        load_telegram_config(sym_dir / "telegram.json")
    with pytest.raises(ValueError, match="符号链接"):
        save_telegram_config(sym_dir / "telegram.json", cfg)


# 测试环境变量回退加载与双形态（原始/URL编码）令牌及代理密码脱敏
def test_telegram_config_from_env_and_dual_form_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "778899:ENV-SECRET-TOKEN")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "-100555666")
    monkeypatch.setenv("TELEGRAM_API_BASE", "https://tg-mirror.example.com/")
    monkeypatch.delenv("TELEGRAM_PROXY", raising=False)
    monkeypatch.setenv("https_proxy", "http://bob:p%40ssPROXY99@127.0.0.1:7890")

    cfg = TelegramStoredConfig.from_env()
    assert cfg.bot_token == "778899:ENV-SECRET-TOKEN"
    assert cfg.allowed_chat_id == "-100555666"
    assert cfg.api_base == "https://tg-mirror.example.com"
    assert cfg.proxy_url == "http://bob:p%40ssPROXY99@127.0.0.1:7890"
    assert cfg.enabled is True

    raw_err = (
        "POST https://tg-mirror.example.com/bot778899:ENV-SECRET-TOKEN/getMe "
        "raw=778899:ENV-SECRET-TOKEN enc=778899%3AENV-SECRET-TOKEN "
        "proxy=http://bob:p%40ssPROXY99@127.0.0.1:7890 decoded=p@ssPROXY99"
    )
    masked_token = redact_telegram_token(raw_err, "778899:ENV-SECRET-TOKEN")
    assert "ENV-SECRET-TOKEN" not in masked_token
    assert "p%40ssPROXY99" not in masked_token

    masked_all = redact_telegram_secrets(
        raw_err,
        bot_token=cfg.bot_token,
        proxy_url=cfg.proxy_url,
        api_base=cfg.api_base,
    )
    assert "ENV-SECRET-TOKEN" not in masked_all
    assert "p@ssPROXY99" not in masked_all
    assert "p%40ssPROXY99" not in masked_all


# 测试 PR #171 凭据防转发守卫：留空令牌禁改 api_base/proxy_url、改 api_base 禁隐式复用已存代理凭据
def test_resolve_telegram_connection_params_anti_forwarding_guard() -> None:
    saved = TelegramStoredConfig(
        bot_token="100100:SAVED-SECRET-TOKEN",
        allowed_chat_id="42",
        proxy_url="http://alice:p%40ssPROXY99@127.0.0.1:7890",
        api_base="https://api.telegram.org",
    )

    # 1) 无已存配置：按入参直出，默认 api_base 为官方地址
    t0, p0, a0 = resolve_telegram_connection_params(None, bot_token="200:NEW", proxy_url="")
    assert (t0, p0, a0) == ("200:NEW", "", DEFAULT_TELEGRAM_API_BASE)

    # 2) 已存配置 + 留空 bot_token 且未变更 api_base/proxy_url：安全复用已存令牌与代理
    t1, p1, a1 = resolve_telegram_connection_params(saved)
    assert (t1, p1, a1) == (saved.bot_token, saved.proxy_url, saved.api_base)

    t2, p2, a2 = resolve_telegram_connection_params(
        saved,
        bot_token="",
        proxy_url=saved.proxy_url,
        api_base="https://api.telegram.org/",
    )
    assert (t2, p2, a2) == (saved.bot_token, saved.proxy_url, saved.api_base)

    # 3) 留空 bot_token 同时修改 api_base：必须硬拒绝，防止已存令牌转发到新地址
    with pytest.raises(ValueError, match="api_base"):
        resolve_telegram_connection_params(saved, bot_token="", api_base="https://evil.example.com")

    # 4) 留空 bot_token 同时修改或清空 proxy_url：必须硬拒绝，防止已存令牌改道外泄
    with pytest.raises(ValueError, match="proxy_url"):
        resolve_telegram_connection_params(saved, bot_token="", proxy_url="")
    with pytest.raises(ValueError, match="proxy_url"):
        resolve_telegram_connection_params(saved, bot_token="", proxy_url="http://127.0.0.1:8888")

    # 5) 填写新 bot_token 并变更 api_base 但省略 proxy_url=None：禁止自动复用已存代理凭据
    with pytest.raises(ValueError, match="proxy_url"):
        resolve_telegram_connection_params(
            saved,
            bot_token="300:FRESH-TOK",
            proxy_url=None,
            api_base="https://mirror.example.com",
        )

    # 6) 填写新 bot_token、变更 api_base 且显式指定 proxy_url=""（直连）：放行
    t3, p3, a3 = resolve_telegram_connection_params(
        saved,
        bot_token="300:FRESH-TOK",
        proxy_url="",
        api_base="https://mirror.example.com/",
    )
    assert (t3, p3, a3) == ("300:FRESH-TOK", "", "https://mirror.example.com")
