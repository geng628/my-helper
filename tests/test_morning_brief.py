import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import unquote

import pytest

from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.channels.feishu_config import FeishuStoredConfig
from personal_assistant.assistant.channels.feishu_events import dispatch_feishu_slash_command
from personal_assistant.assistant.channels.telegram import TelegramChannel
from personal_assistant.assistant.channels.telegram_config import TelegramStoredConfig
from personal_assistant.assistant.schedule_store import ScheduleStore
from personal_assistant.shared.net_http import AsyncSafeHttpClient, SafeHttpResponse
from tests._fakes import ScriptedModelClient

ROOT = Path(__file__).resolve().parents[1]
START = datetime.fromisoformat("2026-12-06T08:00:00+08:00")
DUE = START + timedelta(minutes=30)
PICK = '[{"id":1,"date":"2026-12-06","summary":"调度器上线","why":"适合研究异步任务"}]'


@pytest.fixture
async def app(tmp_path):
    instance = await AssistantApp.create(
        data_root=tmp_path / "data", project_root=ROOT, config_path=ROOT / "config/tools.json",
        llm=ScriptedModelClient([PICK]), now_fn=lambda: START,
    )
    try:
        yield instance
    finally:
        await instance.aclose()


async def test_brief_commands_persist_and_isolate(app):
    tg = TelegramStoredConfig(bot_token="test", allowed_chat_id="123")
    channel = TelegramChannel(app=app, config=tg)
    fs = FeishuStoredConfig(app_id="cli_test", app_secret="test", allowed_open_id="ou_user")

    async def telegram(args):
        return await channel._handle_slash_command(tg, f"/brief {args}")

    async def feishu(args):
        return await dispatch_feishu_slash_command(app, app.bus, fs, f"/brief {args}", channel._cancel_and_wait_inbound_tasks)

    assert "08:30" in await telegram("on")
    assert "未开启" in await feishu("")
    assert "Rust" in await feishu("on 09:10 Rust, Linux")
    assert "09:10" in await feishu("on 09:10 Rust, Linux")
    assert "09:20" in await feishu("on 09:20")
    assert "错误" in await feishu("on 25:00")
    assert "Rust" in await feishu("")
    store = ScheduleStore(app.schedule_store.path)
    assert [(j.chat_id, j.spec) for j in store.list_jobs(active_only=True)] == [(tg.chat_id, "08:30"), (fs.chat_id, "09:20")]
    assert "关闭" in await telegram("off")
    assert "未开启" in await telegram("")
    assert "09:20" in await feishu("")


@pytest.fixture
def http(monkeypatch):
    urls = []
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)

    async def get(self, url, **kwargs):
        urls.append(unquote(url))
        body = ('<a class="result__a" href="https://example.org/news?utm_source=feed">News</a>'
                '<a class="result__a" href="https://example.org/news#top">Copy</a>'
                if "duckduckgo.com" in url else '<p>2026-12-06 a new async scheduler</p>')
        return SafeHttpResponse(url, 200, "text/html", {}, body.encode())

    monkeypatch.setattr(AsyncSafeHttpClient, "get", get)
    return urls


async def test_brief_search_rank_deliver_and_deduplicate(app, http):
    chat = "tg:123"
    await app.state.append_message(chat, "user", "关注私有项目细节")
    await app.state.append_message("other", "user", "其他会话内容")
    await app.brief_command(chat, "on 08:30 Rust")
    sent = []
    engine = app.create_scheduler_engine(deliver=lambda cid, text: sent.append((cid, text)))
    assert (await engine.tick(now=DUE))[0].action == "fired"
    assert len(http) == 2 and "Rust" in http[0] and "私有项目" not in http[0]
    context = app.llm.contexts[0]
    assert not context.tools
    prompt = context.messages[0].content
    assert "私有项目" in prompt and "其他会话内容" not in prompt and "async scheduler" in prompt
    assert len(sent) == 1 and sent[0][0] == chat
    assert all(s in sent[0][1] for s in ("调度器上线", "适合研究异步任务", "https://example.org/news"))
    await engine.tick(now=DUE + timedelta(days=1))
    assert len(http) == 3 and len(sent) == app.llm.calls == 1
    assert len(await app.state.recent_proactive_messages(chat)) == 1


@pytest.mark.parametrize("case", ["late", "cancel", "busy", "retry"])
async def test_brief_delivery_boundaries(app, http, case):
    chat = "tg:123"
    await app.brief_command(chat, "on 08:30 Rust")
    job, = app.schedule_store.list_jobs()
    sent = []
    engine = app.create_scheduler_engine(deliver=lambda cid, text: sent.append(text), is_busy=lambda cid: case == "busy")
    if case == "cancel":
        def cancel(context):
            app.schedule_store.cancel_job(job.job_id, chat_id=chat)
            return PICK
        app.llm = ScriptedModelClient([cancel])
    if case == "retry":
        app.llm = ScriptedModelClient(["invalid", PICK])
    outcome, = await engine.tick(now=DUE.replace(hour=18) if case == "late" else DUE)
    assert not sent
    if case in ("busy", "late"):
        assert not http
        assert outcome.action == ("deferred_busy" if case == "busy" else "fired")
    elif case == "cancel":
        assert app.schedule_store.get_job(job.job_id).status == "cancelled"
    else:
        assert outcome.action == "failed" and not await engine.tick(now=DUE)
        await engine.tick(now=DUE + timedelta(minutes=10))
        assert len(sent) == 1


def test_brief_rejects_unsupported_sources_dates_duplicates_and_extra_links():
    import json
    from personal_assistant.assistant.morning_brief import render_brief

    pick, = json.loads(PICK)
    pages = {n: (f"https://example.org/{n}", "Published Dec 6, 2026") for n in range(1, 5)}
    invalid = [dict(pick, id=9), dict(pick, date="2026-11-01"), dict(pick, date="2026-12-05"),
               dict(pick, summary="https://example.org/fake"), dict(pick, id=True)]
    assert not render_brief(json.dumps(invalid), pages, DUE.date())
    text = render_brief(json.dumps([pick] + [dict(pick, id=n) for n in pages]), pages, DUE.date())
    assert text.count("https://") == 3
    assert all(text.count(f"https://example.org/{n}") == 1 for n in (1, 2, 3))


async def test_brief_failed_search_visible_and_bounded(app, http, monkeypatch):
    async def unavailable(self, url, **kwargs):
        http.append(url)
        raise OSError("no network")

    monkeypatch.setattr(AsyncSafeHttpClient, "get", unavailable)
    chat = "tg:88"
    await app.brief_command(chat, "on 08:30 Rust")
    engine = app.create_scheduler_engine(deliver=lambda cid, text: pytest.fail(text))
    for minutes in (0, 10, 20):
        outcome, = await engine.tick(now=DUE + timedelta(minutes=minutes))
        assert outcome.action == "failed"
    assert "搜索" in await app.brief_command(chat, "")
    attempts = len(http)
    await engine.tick(now=DUE + timedelta(minutes=30))
    assert len(http) == attempts and not app.llm.calls
    assert "搜索" in await app.brief_command(chat, "")


@pytest.mark.parametrize("case", ["noon", "resubscribe", "delivery_update"])
async def test_brief_rechecks_wall_clock_and_subscription(app, http, case):
    chat = "tg:99"
    await app.brief_command(chat, "on 08:30 Rust")
    now = DUE.replace(hour=11, minute=59, second=50)
    sent = []

    def rank(context):
        nonlocal now
        if case == "resubscribe":
            app.schedule_store.add_job(chat_id=chat, kind="brief", schedule_type="daily", spec="09:10", payload="Go")
            return "invalid"
        if case == "noon":
            now += timedelta(seconds=20)
        return PICK

    async def deliver(cid, text):
        sent.append(text)
        if case == "delivery_update":
            await app.brief_command(chat, "on 09:10 Go")

    app.llm = ScriptedModelClient([rank])
    engine = app.create_scheduler_engine(deliver=deliver, now_fn=lambda: now)
    outcome, = await engine.tick()
    job, = app.schedule_store.list_jobs(active_only=True)
    assert len(sent) == int(case == "delivery_update")
    assert not job.last_error and outcome.action != "failed"
    if case != "noon":
        assert job.payload == "Go" and "T09:10" in job.next_run_at


async def test_brief_cancel_after_projection_reuses_receipt(app, http):
    chat = "tg:123"
    await app.brief_command(chat, "on 08:30 Rust")
    sent = []
    engine = app.create_scheduler_engine(deliver=lambda cid, text: sent.append(text))

    def interrupt(scope, cid, detail):
        if detail == "append_proactive_message":
            raise asyncio.CancelledError

    app.state.set_on_change(interrupt)
    with pytest.raises(asyncio.CancelledError):
        await engine.tick(now=DUE)
    app.state.set_on_change(None)
    assert (await engine.tick(now=DUE + timedelta(minutes=1)))[0].action == "fired"
    assert len(sent) == len(await app.state.recent_proactive_messages(chat)) == 1
    assert len(http) == 2 and app.llm.calls == 1
    job, = app.schedule_store.list_jobs()
    assert job.next_run_at == (DUE + timedelta(days=1)).isoformat()
    assert job.last_fired_at == DUE.isoformat()
