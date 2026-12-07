"""纯标准库一次性登录票据与 HttpOnly Cookie 会话原语（web_auth.py）TDD 单元测试。"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from personal_assistant.assistant.web_auth import (
    MAX_ACTIVE_TICKETS,
    SESSION_COOKIE_NAME,
    WebAuthStore,
    format_clear_cookie_header,
    format_set_cookie_header,
    verify_bearer_header,
)


# 构造可控虚拟时钟，供测试确定性推进票据与会话过期时间
class _FakeClock:
    # 初始化起始时间戳（Unix 秒）
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = float(start)

    # 读取当前虚拟时间戳
    def __call__(self) -> float:
        return self.now

    # 将虚拟时钟向前推进指定秒数
    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


# 测试主密钥懒创建、0600 文件与 0700 目录权限，以及跨实例持久化复用
def test_master_secret_lazy_creation_permissions_and_persistence(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    store1 = WebAuthStore(data_root)

    # 构造期绝不提前落盘
    assert not (data_root / "state" / "web_auth.token").exists()
    assert not (data_root / "state" / "web_tickets.json").exists()
    # 未创建密钥前，任何伪造 Cookie 与 Bearer 均返回 False 且不产生写盘副作用
    assert store1.verify_session_cookie(f"{SESSION_COOKIE_NAME}=9999999999.{'a' * 64}") is False
    assert store1.verify_bearer("Bearer nonexistent") is False
    assert not (data_root / "state" / "web_auth.token").exists()

    # 签发票据触发主密钥与票据文件以 0700/0600 落盘
    ticket = store1.issue_ticket()
    assert len(ticket) >= 32
    state_dir = data_root / "state"
    token_path = state_dir / "web_auth.token"
    tickets_path = state_dir / "web_tickets.json"
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(tickets_path.stat().st_mode) == 0o600

    secret = token_path.read_text(encoding="utf-8").strip()
    assert len(secret) >= 32
    assert store1.verify_bearer(f"Bearer {secret}") is True

    # 模拟跨进程新实例（如 --login-url CLI）复用同一主密钥并可互通兑换票据
    store2 = WebAuthStore(data_root)
    assert store2.verify_bearer(f"Bearer {secret}") is True
    session_tok = store2.redeem_ticket(ticket)
    assert session_tok is not None
    assert store1.verify_session_cookie(f"{SESSION_COOKIE_NAME}={session_tok}") is True


# 测试票据落盘仅保存 SHA-256 哈希（绝无明文）、首次兑换后原子销毁且重放必败
def test_ticket_on_disk_sha256_only_and_single_use_redeem(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WebAuthStore(tmp_path / "data", now_fn=clock)

    ticket = store.issue_ticket()
    raw_disk = (tmp_path / "data" / "state" / "web_tickets.json").read_text(encoding="utf-8")
    expected_digest = hashlib.sha256(ticket.encode("utf-8")).hexdigest()
    assert ticket not in raw_disk
    assert expected_digest in raw_disk

    # 首次兑换成功，磁盘记录立即清空，二次重放必返回 None
    session_tok = store.redeem_ticket(ticket)
    assert session_tok is not None
    exp_str, sep, mac_hex = session_tok.partition(".")
    assert sep == "." and exp_str.isdigit() and len(mac_hex) == 64
    assert expected_digest not in (tmp_path / "data" / "state" / "web_tickets.json").read_text(encoding="utf-8")
    assert store.redeem_ticket(ticket) is None
    assert store.redeem_ticket("") is None
    assert store.redeem_ticket("   ") is None
    assert store.redeem_ticket("non-ascii-\x80\xff") is None


# 测试并发竞态：8 线程同时兑换同一张一次性票据，严格保证有且仅有 1 个线程成功（连续 5 轮）
def test_concurrent_ticket_double_redeem_race_allows_exactly_one(tmp_path: Path) -> None:
    store = WebAuthStore(tmp_path / "data")
    for _ in range(5):
        ticket = store.issue_ticket()
        barrier = threading.Barrier(8)
        results: list[str | None] = [None] * 8
        errors: list[BaseException] = []

        # 同步越过栅栏后同时调用 redeem_ticket 制造最高强度竞争
        def _worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                results[idx] = store.redeem_ticket(ticket)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
            assert not th.is_alive()

        assert not errors
        winners = [item for item in results if item is not None]
        assert len(winners) == 1
        assert store.verify_session_cookie(f"{SESSION_COOKIE_NAME}={winners[0]}") is True


# 测试票据过期失效、自动清理过期条目以及活跃票据上限截断
def test_ticket_expiry_pruning_and_active_cap(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WebAuthStore(tmp_path / "data", ticket_ttl_seconds=120, now_fn=clock)

    t1 = store.issue_ticket()
    clock.advance(119.0)
    # 到期前 1 秒仍有效
    t2 = store.issue_ticket(ttl_seconds=10)
    clock.advance(2.0)
    # t1 已满 121 秒，兑换必败
    assert store.redeem_ticket(t1) is None
    # t2 仍有效
    assert store.redeem_ticket(t2) is not None

    # 连续签发超过上限的票据，旧票据被按序淘汰，磁盘仅保留最近 MAX_ACTIVE_TICKETS 条
    issued = [store.issue_ticket() for _ in range(MAX_ACTIVE_TICKETS + 5)]
    stored = json.loads((tmp_path / "data" / "state" / "web_tickets.json").read_text(encoding="utf-8"))
    assert len(stored["tickets"]) == MAX_ACTIVE_TICKETS
    assert store.redeem_ticket(issued[0]) is None
    assert store.redeem_ticket(issued[-1]) is not None


# 测试 HttpOnly Cookie 校验、多 Cookie 共存、过期淘汰、篡改/伪造拦截与 Set-Cookie 格式化
def test_session_cookie_verification_expiry_forgery_and_headers(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WebAuthStore(tmp_path / "data", session_ttl_seconds=3600, now_fn=clock)
    other_store = WebAuthStore(tmp_path / "other_data", session_ttl_seconds=3600, now_fn=clock)

    ticket = store.issue_ticket()
    token = store.redeem_ticket(ticket)
    assert token is not None

    # 标准多值 Cookie 头可准确提取并验签
    assert store.verify_session_cookie(f"theme=dark; {SESSION_COOKIE_NAME}={token}; lang=zh") is True
    assert store.verify_session_cookie(f'{SESSION_COOKIE_NAME}="{token}"') is True

    # 篡改过期时间、篡改签名、格式异常或异源密钥签名均必须拒绝
    exp_str, _, mac_hex = token.partition(".")
    tampered_exp = f"{int(exp_str) + 100}.{mac_hex}"
    flipped_mac = f"{exp_str}.{'0' if mac_hex[0] != '0' else '1'}{mac_hex[1:]}"
    for bad_cookie in (
        "",
        "other=123",
        f"{SESSION_COOKIE_NAME}=",
        f"{SESSION_COOKIE_NAME}=not-a-token",
        f"{SESSION_COOKIE_NAME}={tampered_exp}",
        f"{SESSION_COOKIE_NAME}={flipped_mac}",
        f"{SESSION_COOKIE_NAME}={exp_str}.short",
        f"{SESSION_COOKIE_NAME}={exp_str}.{mac_hex}.extra",
        f"{SESSION_COOKIE_NAME}=\x80\xff",
        f"{SESSION_COOKIE_NAME}=\xb2.{mac_hex}",
        f"{SESSION_COOKIE_NAME}=\xb3.{mac_hex}",
        f"{SESSION_COOKIE_NAME}=\xb9.{mac_hex}",
        f"{SESSION_COOKIE_NAME}={'9' * 5000}.{mac_hex}",
    ):
        assert store.verify_session_cookie(bad_cookie) is False, f"应拒绝伪造 Cookie: {bad_cookie!r}"

    other_tok = other_store.redeem_ticket(other_store.issue_ticket())
    assert other_tok is not None
    assert store.verify_session_cookie(f"{SESSION_COOKIE_NAME}={other_tok}") is False

    # 推进虚拟时钟到过期时刻，Cookie 立即失效
    clock.advance(3600.0)
    assert store.verify_session_cookie(f"{SESSION_COOKIE_NAME}={token}") is False

    # Set-Cookie 与清除头格式校验
    set_hdr = format_set_cookie_header(token, max_age=3600)
    assert set_hdr == f"{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=3600"
    assert format_set_cookie_header(token) == f"{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/"
    clear_hdr = format_clear_cookie_header()
    assert clear_hdr == f"{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"


# 测试 build_login_url、Bearer 恒定时间校验（含额外覆盖令牌）与非法构造参数校验
def test_build_login_url_bearer_override_and_validation(tmp_path: Path) -> None:
    store = WebAuthStore(tmp_path / "data")
    login_url = store.build_login_url("http://127.0.0.1:8765/")
    assert login_url.startswith("http://127.0.0.1:8765/#t=")
    raw_ticket = login_url.split("#t=", 1)[1]
    assert store.redeem_ticket(raw_ticket) is not None

    with pytest.raises(ValueError, match="base_url"):
        store.build_login_url("javascript:alert(1)")

    assert store.verify_bearer("Bearer explicit-override", extra_token="explicit-override") is True
    assert store.verify_bearer("Bearer wrong", extra_token="explicit-override") is False
    assert verify_bearer_header("Basic abc", ("abc",)) is False
    assert verify_bearer_header("Bearer ", ("abc",)) is False
    assert verify_bearer_header("Bearer \x80\xff", ("abc",)) is False

    with pytest.raises(ValueError):
        WebAuthStore(tmp_path / "bad", ticket_ttl_seconds=0)
    with pytest.raises(ValueError):
        WebAuthStore(tmp_path / "bad", session_ttl_seconds=-1)


# 测试数据目录、state 目录、web_auth.token 与 web_tickets.json 的有效与悬空符号链接一律被拒绝
def test_symlink_and_corrupt_file_rejection(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "secret.txt"
    outside_file.write_text("decoy", encoding="utf-8")

    # 1. data_root 本身是符号链接
    linked_root = tmp_path / "linked_data"
    os.symlink(outside, linked_root)
    with pytest.raises(ValueError, match="符号链接"):
        WebAuthStore(linked_root)

    # 2. data/state 是悬空符号链接
    d_state_dangle = tmp_path / "d_state_dangle"
    d_state_dangle.mkdir()
    os.symlink(tmp_path / "does_not_exist", d_state_dangle / "state")
    store_dangle = WebAuthStore(d_state_dangle)
    with pytest.raises(ValueError, match="符号链接"):
        store_dangle.issue_ticket()
    with pytest.raises(ValueError, match="符号链接"):
        store_dangle.verify_session_cookie(f"{SESSION_COOKIE_NAME}=1.{'a' * 64}")

    # 3. web_auth.token 是符号链接（有效与悬空）
    d_tok = tmp_path / "d_tok"
    (d_tok / "state").mkdir(parents=True)
    os.symlink(outside_file, d_tok / "state" / "web_auth.token")
    store_tok = WebAuthStore(d_tok)
    with pytest.raises(ValueError, match="符号链接"):
        store_tok.issue_ticket()

    # 4. web_tickets.json 是悬空符号链接
    d_tkt = tmp_path / "d_tkt"
    (d_tkt / "state").mkdir(parents=True)
    os.symlink(tmp_path / "missing_tickets.json", d_tkt / "state" / "web_tickets.json")
    store_tkt = WebAuthStore(d_tkt)
    with pytest.raises(ValueError, match="符号链接"):
        store_tkt.issue_ticket()
    with pytest.raises(ValueError, match="符号链接"):
        store_tkt.redeem_ticket("any")

    # 5. 损坏的 web_tickets.json 与空 web_auth.token 严格 fail-loud
    d_bad = tmp_path / "d_bad"
    (d_bad / "state").mkdir(parents=True)
    (d_bad / "state" / "web_tickets.json").write_text("{corrupt", encoding="utf-8")
    store_bad = WebAuthStore(d_bad)
    with pytest.raises(ValueError, match="损坏"):
        store_bad.issue_ticket()
    (d_bad / "state" / "web_tickets.json").write_text('{"tickets": "not-a-list"}', encoding="utf-8")
    with pytest.raises(ValueError, match="损坏"):
        store_bad.redeem_ticket("x")
    (d_bad / "state" / "web_tickets.json").write_text('{"tickets": [{"hash": "short", "expires_at": 1}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="损坏"):
        store_bad.redeem_ticket("x")
    (d_bad / "state" / "web_auth.token").write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="为空或损坏"):
        store_bad.verify_bearer("Bearer x")

    # 6. 非法 Set-Cookie 参数严格拒绝
    with pytest.raises(ValueError):
        format_set_cookie_header("bad;token")
    with pytest.raises(ValueError):
        format_set_cookie_header("123.abc", max_age=-1)

    # 7. 服务端先于 --login-url 实例化时，跨实例后建密钥与票据仍可无缝互通兑换
    d_cross = tmp_path / "d_cross"
    srv_store = WebAuthStore(d_cross)
    cli_store = WebAuthStore(d_cross)
    assert not hasattr(srv_store, "_lock")
    tkt = cli_store.issue_ticket()
    sess = srv_store.redeem_ticket(tkt)
    assert sess is not None
    assert cli_store.verify_session_cookie(f"{SESSION_COOKIE_NAME}={sess}") is True


# 验证去线程锁后仍严格保留 POSIX fcntl.flock 跨进程目录排他锁：独立子进程持有 LOCK_EX 时，主进程 issue_ticket 阻塞直至释放
def test_cross_process_posix_flock_serializes_login_url_and_server(tmp_path: Path) -> None:
    data_root = tmp_path / "flock_data"
    state_dir = data_root / "state"
    state_dir.mkdir(parents=True, mode=0o700)
    store = WebAuthStore(data_root)
    assert not hasattr(store, "_lock")

    # 启动独立子进程对 state_dir 持有 fcntl.LOCK_EX 0.35 秒，模拟 --login-url 与运行中服务端跨进程并发写盘
    ready_file = tmp_path / "lock_ready"
    holder_code = (
        "import fcntl, os, sys, time\n"
        "from pathlib import Path\n"
        "state_dir, ready_path = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "fd = os.open(state_dir, os.O_RDONLY)\n"
        "try:\n"
        "    fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "    ready_path.write_text('locked', encoding='utf-8')\n"
        "    time.sleep(0.35)\n"
        "finally:\n"
        "    fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "    os.close(fd)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", holder_code, str(state_dir), str(ready_file)])
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists():
            assert proc.poll() is None, "持锁子进程意外提前退出"
            assert time.monotonic() < deadline, "等待子进程拿到 flock 超时"
            time.sleep(0.01)

        # 验证子进程确实持有非阻塞排他锁，随后主进程 issue_ticket 必须等待子进程释放后才落盘返回
        probe_fd = os.open(state_dir, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)

        t0 = time.monotonic()
        ticket = store.issue_ticket()
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.25, f"issue_ticket 未被跨进程 fcntl.flock 串行阻塞（elapsed={elapsed:.3f}s）"
        assert store.redeem_ticket(ticket) is not None
    finally:
        proc.wait(timeout=5.0)
