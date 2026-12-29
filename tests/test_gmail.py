import base64
import hashlib
import json
import stat
from datetime import timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.runtime import AssistantRuntime
from tests._fakes import MockChannel, ScriptedModelClient
from tests._harness import shanghai_dt

NOW = shanghai_dt(2026, 12, 8, 10, 0)
CHAT = "feishu:1001"
SCOPE = "https://www.googleapis.com/auth/gmail.metadata"


async def test_gmail_desktop_authorization(tmp_path):
    from scripts.gmail_auth import authorize

    client = tmp_path / "desktop.json"
    client.write_text(json.dumps({"installed": {"client_id": "desktop", "client_secret": "secret"}}))
    observed = {}

    async def consent(url):
        parsed = urlsplit(url)
        assert parsed.hostname == "accounts.google.com"
        query = parse_qs(parsed.query)
        assert query["scope"] == [SCOPE] and query["code_challenge_method"] == ["S256"]
        assert query["access_type"] == ["offline"]
        observed.update(query)
        async with httpx.AsyncClient(trust_env=False) as browser:
            callback = query["redirect_uri"][0]
            assert callback.startswith("http://127.0.0.1:")
            bad = await browser.get(callback, params={"state": "stale", "code": "bad"})
            assert bad.status_code == 400
            good = await browser.get(callback, params={"state": query["state"][0], "code": "example"})
            assert good.status_code == 200

    def exchange(request):
        assert str(request.url) == "https://oauth2.googleapis.com/token"
        form = parse_qs(request.content.decode())
        assert form["code"] == ["example"] and form["redirect_uri"] == observed["redirect_uri"]
        challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"][0].encode()).digest())
        assert observed["code_challenge"] == [challenge.decode().rstrip("=")]
        return httpx.Response(200, json={"scope": SCOPE, "refresh_token": "example-refresh", "access_token": "transient"})

    await authorize(client, tmp_path, consent, transport=httpx.MockTransport(exchange))
    path = tmp_path / "config/gmail.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert json.loads(path.read_text())["refresh_token"] == "example-refresh"
    assert "transient" not in path.read_text()


@pytest.fixture
async def inbox(tmp_path):
    data = tmp_path / "data"
    app = await AssistantApp.create(data_root=data, llm=ScriptedModelClient([]), now_fn=lambda: NOW)
    runtime = AssistantRuntime(app, start_watchman=False, start_scheduler=False, start_idle_consolidator=False)
    target = MockChannel.opaque()
    other = MockChannel.opaque("telegram", allowed_chat_id="telegram:1", receives_proactive_mirror=True)
    runtime.register_channel(target)
    runtime.register_channel(other)
    try:
        yield app, runtime, target, other
    finally:
        await runtime.aclose()


async def test_gmail_opt_in_requires_local_grant(inbox):
    app, _, target, _ = inbox
    assert "gmail_auth" in await app.gmail.command(CHAT, "on")
    assert not target.delivered and not (app.data_root / "config/gmail.json").exists()


@pytest.fixture
def gmail(inbox):
    from personal_assistant.assistant.gmail import save_grant

    app, _, _, _ = inbox
    save_grant(app.data_root, "desktop", "secret", "example-refresh")
    calls = []
    routes = {
        "profile": {"historyId": "100"},
        "history": {"historyId": "105", "history": [
            {"id": "101", "messagesAdded": [{"message": {"id": m}} for m in ("ab", "cd", "ef", "aa")]},
            {"id": "104", "labelsAdded": [{"labelIds": ["IMPORTANT"], "message": {"id": "ab"}}]},
        ]},
    }
    for mid, labels in [("ab", ["INBOX", "IMPORTANT", "UNREAD"]), ("cd", ["INBOX", "UNREAD"]),
                        ("ef", ["INBOX", "IMPORTANT"]), ("aa", ["IMPORTANT", "UNREAD"])]:
        routes[f"messages/{mid}"] = {
            "id": mid, "labelIds": labels, "internalDate": str(int(NOW.timestamp() + 10) * 1000),
            "payload": {"headers": [{"name": "Subject", "value": f"面试时间{mid}\n[通知](https://example.org)"},
                                    {"name": "From", "value": "Alice <a@example.org>"}]},
        }

    def handle(request):
        calls.append(request)
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "example-access", "scope": SCOPE})
        key = request.url.path.split("/me/")[1]
        result = routes[key]
        return httpx.Response(result) if isinstance(result, int) else httpx.Response(200, json=result)

    app.gmail.transport = httpx.MockTransport(handle)
    return calls, routes


async def test_gmail_real_watch_tick_private_unread_only_and_restart(inbox, gmail):
    app, rt, target, other = inbox
    calls, routes = gmail
    assert "已开启" in await app.gmail.command(CHAT, "on")
    assert [r.url.path.rsplit("/", 1)[-1] for r in calls] == ["token", "profile"]
    assert not target.delivered
    assert "已开启" in await app.gmail.command(CHAT, "on")
    assert "面试" not in await app.gmail.command("telegram:1", "list")
    await rt.watchman_service.run_once(now=NOW + timedelta(minutes=10))
    notice, = target.delivered
    assert "面试时间ab" in notice.text and "Alice" in notice.text
    assert all(s not in notice.text for s in ("https://example.org", "面试时间cd", "面试时间ef", "面试时间aa"))
    assert not other.delivered and not app.llm.calls and not await app.state.recent_proactive_messages(CHAT)
    assert all(r.method == "GET" and r.url.host == "gmail.googleapis.com" and
               r.headers["authorization"] == "Bearer example-access" for r in calls if r.url.path != "/token")
    reads = [r for r in calls if "/messages/" in r.url.path]
    assert reads and all(r.url.params["format"] == "metadata" for r in reads)
    assert all("面试" not in p.read_text() for p in (app.data_root / "config").glob("*.json"))
    from personal_assistant.assistant.gmail import GmailAlerts
    app.gmail = GmailAlerts(app.data_root, now_fn=app.now, transport=app.gmail.transport)
    await rt.watchman_service.run_once(now=NOW + timedelta(minutes=20))
    assert [r.url.params["startHistoryId"] for r in calls if r.url.path.endswith("/history")] == ["100", "105"]
    assert len(target.delivered) == 1


@pytest.mark.parametrize("case", ["quiet", "offline", "failed", "expired", "disabled"])
async def test_gmail_progress_only_after_delivery(inbox, gmail, case):
    app, rt, target, _ = inbox
    calls, routes = gmail
    await app.gmail.command(CHAT, "on")
    if case == "quiet":
        await rt.watchman_service.run_once(now=NOW.replace(hour=23))
    elif case == "disabled":
        assert "已关闭" in await app.gmail.command(CHAT, "off")
        await rt.watchman_service.run_once(now=NOW)
        assert len(calls) == 2 and not target.delivered
        return
    elif case == "expired":
        routes["history"] = 404
        routes["profile"] = {"historyId": "110"}
        routes["messages"] = {"messages": [{"id": "ab"}, {"id": "bb"}]}
        routes["messages/bb"] = dict(routes["messages/ab"], id="bb", internalDate="123")
    else:
        target.ready = case != "offline"
        target.fail_deliver = case == "failed"
        await rt.watchman_service.run_once(now=NOW + timedelta(minutes=1))
        assert not target.delivered
        target.ready = True
        target.fail_deliver = False
    await rt.watchman_service.run_once(now=NOW + timedelta(days=1))
    assert len(target.delivered) == 1
    if case == "expired":
        assert target.delivered[0].text.count("面试时间") == 1
        assert any(set(r.url.params.get_list("labelIds")) == {"IMPORTANT","INBOX","UNREAD"} for r in calls)
    if case == "failed":
        assert [r.url.params["startHistoryId"] for r in calls if r.url.path.endswith("/history")] == ["100","100"]


async def test_gmail_slash_commands_and_reauthorization(inbox, gmail):
    from personal_assistant.assistant.channels.feishu_config import FeishuStoredConfig
    from personal_assistant.assistant.channels.feishu_events import dispatch_feishu_slash_command
    from personal_assistant.assistant.channels.telegram import TelegramChannel
    from personal_assistant.assistant.channels.telegram_config import TelegramStoredConfig
    from personal_assistant.assistant.gmail import save_grant

    app, _, _, _ = inbox
    calls, routes = gmail
    routes["messages"] = {"messages": [{"id": "ab"}]}
    tg = TelegramStoredConfig(bot_token="test", allowed_chat_id="123")
    channel = TelegramChannel(app=app, config=tg)
    group = TelegramStoredConfig(bot_token="test", allowed_chat_id="-123")
    assert "仅支持私聊" in await channel._handle_slash_command(group, "/gmail on")
    assert not calls
    assert "已开启" in await channel._handle_slash_command(tg, "/gmail on")
    assert "面试时间ab" in await channel._handle_slash_command(tg, "/gmail list")
    fs = FeishuStoredConfig(app_id="cli_test", app_secret="test", allowed_open_id="ou_user")
    save_grant(app.data_root, "desktop", "secret", "new-grant")
    assert "未开启" in await app.gmail.command(tg.chat_id, "")
    assert "已开启" in await dispatch_feishu_slash_command(
        app, app.bus, fs, "/gmail on", channel._cancel_and_wait_inbound_tasks,
    )
    assert "其他私聊" in await app.gmail.command(tg.chat_id, "off")


async def test_gmail_large_changes_resume_in_bounded_batches(inbox, gmail):
    app, runtime, target, _ = inbox
    calls, routes = gmail
    await app.gmail.command(CHAT, "on")
    messages = [{"message": {"id": str(n)}} for n in range(51)]
    routes["history"] = {"historyId": "300", "history": [{"messagesAdded": messages}]}
    for n in range(51):
        routes[f"messages/{n}"] = dict(routes["messages/ab" if n in (0, 50) else "messages/cd"], id=str(n))
    await runtime.watchman_service.run_once(now=NOW)
    assert len([r for r in calls if "/messages/" in r.url.path]) <= 25
    for n in (1, 2):
        await runtime.watchman_service.run_once(now=NOW + timedelta(minutes=n * 10))
    assert len(target.delivered) == 2
    assert len([r for r in calls if "/messages/" in r.url.path]) == 51


@pytest.mark.parametrize("case", ["bad_scope", "revoke", "stop"])
async def test_gmail_unavailable_and_cancelled_inflight(inbox, gmail, case):
    app, runtime, target, _ = inbox
    await app.gmail.command(CHAT, "on")

    original = app.gmail.transport

    async def handle(request):
        if case == "stop":
            if request.url.path.endswith("/messages/ab"):
                await app.gmail.command(CHAT, "off")
            return await original.handle_async_request(request)
        return httpx.Response(400 if case == "revoke" else 200,
                              json={"scope": "gmail.modify", "access_token": "do-not-show"})

    app.gmail.transport = httpx.MockTransport(handle)
    await runtime.watchman_service.run_once(now=NOW)
    status = await app.gmail.command(CHAT, "")
    assert not target.delivered and "do-not-show" not in status
    assert ("未开启" if case == "stop" else "Google") in status


async def test_gmail_sent_before_checkpoint_failure_is_not_resent(inbox, gmail, monkeypatch):
    from personal_assistant.assistant import gmail as module

    app, rt, target, _ = inbox
    await app.gmail.command(CHAT, "on")
    original = module.atomic_write_text

    def full_disk(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module, "atomic_write_text", full_disk)
    await rt.watchman_service.run_once(now=NOW)
    assert len(target.delivered) == 1
    monkeypatch.setattr(module, "atomic_write_text", original)
    await rt.watchman_service.run_once(now=NOW + timedelta(minutes=10))
    assert len(target.delivered) == 1
    assert json.loads((app.data_root / "config/gmail-alerts.json").read_text())["cursor"] == "105"


async def test_gmail_quiet_period_begins_while_fetching(inbox, gmail, monkeypatch):
    app, rt, target, _ = inbox
    await app.gmail.command(CHAT, "on")
    original = app.gmail.transport

    async def get(request):
        if request.url.path.endswith("/messages/ab"):
            monkeypatch.setattr(app, "now", lambda: NOW.replace(hour=23))
        return await original.handle_async_request(request)

    app.gmail.transport = httpx.MockTransport(get)
    await rt.watchman_service.run_once(now=NOW.replace(hour=22, minute=59))
    assert not target.delivered


async def test_gmail_malformed_subject_does_not_block_other_messages(inbox, gmail):
    app, rt, target, _ = inbox
    _, routes = gmail
    routes["messages/cd"] = dict(routes["messages/ab"], id="cd",
                                  payload={"headers": [{"name": "Subject", "value": "=?UTF-8?B?A?="}]})
    routes["messages"] = {"messages": [{"id": "cd"}, {"id": "ab"}]}
    await app.gmail.command(CHAT, "on")
    await rt.watchman_service.run_once(now=NOW)
    assert len(target.delivered) == 1 and "面试时间ab" in target.delivered[0].text
    assert "面试时间ab" in await app.gmail.command(CHAT, "list")
    assert json.loads((app.data_root / "config/gmail-alerts.json").read_text())["cursor"] == "105"


async def test_gmail_list_ignores_concurrent_cursor_progress(inbox, gmail):
    app, rt, _, _ = inbox
    _, routes = gmail
    routes["messages"] = {"messages": [{"id": "ab"}]}
    await app.gmail.command(CHAT, "on")
    original = app.gmail.transport

    async def advance(request):
        if request.url.path.endswith("/messages"):
            await rt.watchman_service.run_once(now=NOW)
        return await original.handle_async_request(request)

    app.gmail.transport = httpx.MockTransport(advance)
    assert "面试时间ab" in await app.gmail.command(CHAT, "list")


async def test_gmail_proxy_is_explicit_and_rejects_unsafe_configuration(monkeypatch):
    import asyncio
    from personal_assistant.assistant.gmail import GmailError, gmail_client

    tunnels = []

    async def reject(reader, writer):
        headers = await reader.readuntil(b"\r\n\r\n")
        tunnels.append(headers.splitlines()[0])
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(reject, "127.0.0.1", 0) as server:
        monkeypatch.setenv("MY_HELPER_GMAIL_PROXY", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        async with gmail_client() as client:
            with pytest.raises(httpx.ProxyError):
                await client.get("profile")
    assert tunnels == [b"CONNECT gmail.googleapis.com:443 HTTP/1.1"]
    monkeypatch.setenv("MY_HELPER_GMAIL_PROXY", "socks5://user:private@localhost:9999")
    with pytest.raises(GmailError) as err:
        gmail_client()
    assert "private" not in str(err.value)


async def test_gmail_status_tracks_live_service_and_success_across_restart(inbox, gmail):
    from personal_assistant.assistant.gmail import GmailAlerts
    from tests._harness import wait_until

    app, rt, target, _ = inbox
    calls, routes = gmail
    await rt.start()
    await rt.reconfigure_watchman(watch_interval=0)
    reply = await app.gmail.command(CHAT, "on")
    assert "已开启" in reply and "巡检已关闭" in reply
    assert "尚无成功记录" in await app.gmail.command(CHAT, "")
    assert len(calls) == 2
    routes["history"] = {"historyId": "100"}
    await rt.reconfigure_watchman(watch_interval=600)
    await wait_until(lambda: "last_success" in json.loads((app.data_root / "config/gmail-alerts.json").read_text()))
    running = await app.gmail.command(CHAT, "")
    assert "巡检运行中" in running and "600 秒" in running
    assert "2026-12-08 10:00" in running and not target.delivered
    await rt.reconfigure_watchman(watch_interval=0)
    assert "巡检已关闭" in await app.gmail.command(CHAT, "")
    restarted = GmailAlerts(app.data_root, now_fn=app.now)
    assert "2026-12-08 10:00" in await restarted.command(CHAT, "")


async def test_gmail_check_probes_only_profile_without_mutating_subscription(inbox, gmail):
    app, rt, target, _ = inbox
    calls, routes = gmail
    path = app.data_root / "config/gmail-alerts.json"
    initial = await app.gmail.command(CHAT, "check")
    assert "未开启" in initial and "授权验证通过" in initial
    assert not path.exists()
    await app.gmail.command(CHAT, "on")
    routes["profile"] = {"historyId": "998", "emailAddress": "private@example.org"}
    before = path.read_bytes()
    calls.clear()
    assert "其他私聊" in await app.gmail.command("telegram:1", "check")
    assert not calls
    result = await app.gmail.command(CHAT, "check")
    assert "授权验证通过" in result and "巡检未运行" in result and "尚无成功记录" in result
    assert all(x not in result for x in ("private", "998", "example-access"))
    assert [r.url.path.rsplit("/", 1)[-1] for r in calls] == ["token", "profile"]
    assert calls[-1].url.params["fields"] == "historyId"
    assert path.read_bytes() == before and not target.delivered and not app.llm.calls


@pytest.mark.parametrize(("case", "expected"), [("denied", "403"), ("timeout", "超时"), ("invalid", "格式异常")])
async def test_gmail_check_failure_is_actionable_and_private(inbox, gmail, case, expected):
    app, rt, target, _ = inbox
    await app.gmail.command(CHAT, "on")
    original = app.gmail.transport

    async def handle(request):
        if request.url.path.endswith("/token"):
            return await original.handle_async_request(request)
        if case == "timeout":
            raise httpx.ConnectTimeout("private response data")
        return httpx.Response(403 if case == "denied" else 200, json={"detail": "private response data"})

    app.gmail.transport = httpx.MockTransport(handle)
    result = await app.gmail.command(CHAT, "check")
    assert expected in result and "private" not in result and "授权验证通过" not in result
    assert "巡检未运行" in result and not target.delivered


async def test_gmail_self_check_distinguishes_missing_grant_and_replaced_grant(inbox):
    from personal_assistant.assistant.gmail import save_grant

    app, _, _, _ = inbox
    missing = await app.gmail.command(CHAT, "check")
    assert "未授权" in missing and "gmail_auth" in missing and "巡检未运行" in missing
    save_grant(app.data_root, "desktop", "secret", "original")

    async def replace_grant(request):
        if request.url.path.endswith("/token"):
            return httpx.Response(200, json={"access_token": "example", "scope": SCOPE})
        save_grant(app.data_root, "desktop", "secret", "replacement")
        return httpx.Response(200, json={"historyId": "222"})

    app.gmail.transport = httpx.MockTransport(replace_grant)
    result = await app.gmail.command(CHAT, "check")
    assert "重新自检" in result and "通过" not in result


async def test_gmail_failed_poll_does_not_advance_success_or_leak_details(inbox, gmail):
    app, rt, _, _ = inbox
    _, routes = gmail
    await app.gmail.command(CHAT, "on")
    await rt.watchman_service.run_once(now=NOW)
    from personal_assistant.assistant.gmail import GmailAlerts
    app.gmail = GmailAlerts(app.data_root, now_fn=lambda: NOW + timedelta(minutes=10), transport=app.gmail.transport)
    routes["history"] = 403
    await rt.watchman_service.run_once(now=NOW + timedelta(minutes=10))
    result = await app.gmail.command(CHAT, "check")
    assert "授权验证通过" in result and "上次巡检失败" in result and "403" in result
    assert "2026-12-08 10:00" in result and "面试" not in result
    routes["history"] = {"historyId": "106"}
    await rt.watchman_service.run_once(now=NOW + timedelta(minutes=20))
    assert "上次巡检失败" not in await app.gmail.command(CHAT, "")


async def test_gmail_late_poll_error_stays_with_original_subscription(inbox, gmail):
    app, rt, target, other = inbox
    await app.gmail.command(CHAT, "on")
    original = app.gmail.transport

    async def switch_chat(request):
        if request.url.path.endswith("/history"):
            await app.gmail.command(CHAT, "off")
            await app.gmail.command("telegram:1", "on")
            return httpx.Response(403)
        return await original.handle_async_request(request)

    app.gmail.transport = httpx.MockTransport(switch_chat)
    await rt.watchman_service.run_once(now=NOW)
    reply = await app.gmail.command("telegram:1", "check")
    assert "已开启" in reply and "上次巡检失败" not in reply
    assert not target.delivered and not other.delivered
