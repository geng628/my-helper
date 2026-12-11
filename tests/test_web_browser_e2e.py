"""真实浏览器 Playwright 端到端验证：零构建模块化前端（/static/css/* + /static/js/*）全链路 4 大核心旅程。"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright.async_api import ConsoleMessage, Page, Request as PwRequest, Response as PwResponse, async_playwright, expect
from starlette.responses import Response

from personal_assistant.assistant.app import build_app
from personal_assistant.assistant.channels.web import WebChannel
from personal_assistant.assistant.events import BackgroundTaskCompleted, StateChanged
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.web_auth import WebAuthStore
from personal_assistant.shared.primitives import REPO_ROOT
from tests._harness import MockOpenAISSEServer, openai_text_sse, openai_tool_calls_sse, wait_until


# 自动探测宿主机可用的系统 Chrome / Chromium（支持 MY_HELPER_CHROME_BIN 覆写），缺失时回退 Playwright 内置 Chromium
def find_system_chrome() -> str | None:
    override = os.getenv("MY_HELPER_CHROME_BIN", "").strip()
    if override and Path(override).is_file():
        return override
    for cand in (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


class _PageAudit:
    """收集单页控制台错误、未捕获异常、失败静态资源与非法外部网络请求。"""

    def __init__(self) -> None:
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.failed_static: list[str] = []
        self.external_requests: list[str] = []
        self.loaded_static: set[str] = set()

    def attach(self, page: Page) -> None:
        def _on_console(msg: ConsoleMessage) -> None:
            if msg.type == "error":
                self.console_errors.append(msg.text)

        def _on_pageerror(err: Exception) -> None:
            self.page_errors.append(str(err))

        def _on_request(req: PwRequest) -> None:
            url = req.url
            if url.startswith(("data:", "blob:", "about:")):
                return
            host = (urlparse(url).hostname or "").lower()
            if host not in {"127.0.0.1", "localhost", "::1"}:
                self.external_requests.append(url)

        def _on_response(resp: PwResponse) -> None:
            path = urlparse(resp.url).path
            if path.startswith("/static/"):
                if resp.status >= 400:
                    self.failed_static.append(f"{resp.status} {path}")
                else:
                    self.loaded_static.add(path)

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("request", _on_request)
        page.on("response", _on_response)

    def assert_clean(self, *, check_static_bundle: bool = True) -> None:
        assert not self.console_errors, f"检测到 console.error：{self.console_errors}"
        assert not self.page_errors, f"检测到 pageerror：{self.page_errors}"
        assert not self.failed_static, f"检测到静态资源加载失败：{self.failed_static}"
        assert not self.external_requests, f"检测到非法外部网络请求：{self.external_requests}"
        if check_static_bundle:
            assert "/static/css/tokens.css" in self.loaded_static
            assert "/static/css/overlays.css" in self.loaded_static
            assert "/static/js/main.js" in self.loaded_static
            assert len([p for p in self.loaded_static if p.startswith("/static/css/")]) == 9
            assert len([p for p in self.loaded_static if p.startswith("/static/js/")]) >= 18


@contextlib.asynccontextmanager
async def _open_browser_page(
    *,
    viewport: tuple[int, int] = (1440, 900),
) -> AsyncIterator[tuple[Page, _PageAudit]]:
    chrome_bin = find_system_chrome()
    async with async_playwright() as pw:
        try:
            browser = await pw.chromium.launch(
                executable_path=chrome_bin,
                headless=True,
                args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
            )
        except Exception as exc:
            require_env = os.getenv("MY_HELPER_REQUIRE_BROWSER_E2E", "").strip().lower() in {"1", "true", "yes"}
            in_ci = os.getenv("CI", "").strip().lower() in {"1", "true", "yes"}
            if require_env or in_ci:
                pytest.fail(f"CI 或 MY_HELPER_REQUIRE_BROWSER_E2E=1 下无法启动 Chromium：{exc}")
            pytest.skip(f"本机无可用 Chrome/Chromium 且未安装 Playwright 浏览器：{exc}")
            raise AssertionError("unreachable") from exc
        context = await browser.new_context(viewport={"width": viewport[0], "height": viewport[1]})
        page = await context.new_page()
        page.set_default_timeout(10000)
        audit = _PageAudit()
        audit.attach(page)
        try:
            yield page, audit
        finally:
            await context.close()
            await browser.close()


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "LLM_MODE", "LLM_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOWED_CHAT_ID",
        "MY_HELPER_WEB_TOKEN", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)


def _write_models_dsl(
    data_root: Path,
    base_url: str,
    *,
    api: str = "openai-completions",
    extra_models: str = "",
) -> None:
    cfg_dir = data_root / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    dsl = (
        "default primary\n"
        "consolidator primary\n\n"
        "model primary {\n"
        f"  api {api}\n"
        f"  base_url {base_url}\n"
        "  model alpha-model\n"
        "  api_key sk-e2e-alpha\n"
        "}\n"
        + extra_models
    )
    (cfg_dir / "models.dsl").write_text(dsl, encoding="utf-8")


# 旅程 1：一次性 #t= 自动登录清 hash -> 思维链 + 工具调用 + send_file 出站附件下载卡片 -> 刷新保留历史与卡片
async def test_playwright_login_streaming_thinking_tool_send_file_and_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    call_count = 0

    def _respond(_payload: dict[str, object]) -> Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            think_frame = {
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "先检查工作区并回传周报附件…"}, "finish_reason": None}]
            }
            raw = (
                f"data: {json.dumps(think_frame, ensure_ascii=False)}\n\n".encode("utf-8")
                + openai_tool_calls_sse([("call_send_1", "send_file", {"path": "report.txt", "caption": "周报附件"})])
            )
            return Response(raw, media_type="text/event-stream")
        return Response(
            openai_text_sse("已为你准备好 **周报附件**，点击下方卡片即可安全下载。"),
            media_type="text/event-stream",
        )

    mock_llm = MockOpenAISSEServer("sk-e2e-alpha", _respond)
    llm_base = await mock_llm.start()
    data_root = tmp_path / "data"
    _write_models_dsl(data_root, llm_base, api="openai-reasoning")
    ws = data_root / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "report.txt").write_text("weekly-report-content-ok\n", encoding="utf-8")

    auth_store = WebAuthStore(data_root / "config" / "web_auth.json")
    ticket = auth_store.issue_ticket()
    app = await build_app(
        data_root=data_root, config_root=REPO_ROOT / "config", user_config_dir=data_root / "config",
        project_root=REPO_ROOT, auto_consolidate=False, auto_compact=False,
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0, auth_store=auth_store)
    runtime.register_channel(web)
    await runtime.start()

    try:
        async with _open_browser_page() as (page, audit):
            await page.goto(f"{web.base_url}/#t={ticket}", wait_until="domcontentloaded")
            await expect(page.locator("#loginOverlay")).not_to_have_class("login-overlay open")
            await expect(page.locator("#statusDot")).to_have_class("status-dot ok")
            assert await page.evaluate("() => window.location.hash") == ""

            await page.fill("#input", "请把周报发给我")
            await page.click("#btnSend")

            assistant_msg = page.locator("#chat .msg.assistant").last
            await expect(assistant_msg.locator(".bubble")).to_contain_text("周报附件")
            await expect(assistant_msg.locator("details.thinking")).to_have_count(1)
            await expect(assistant_msg.locator("details.tools")).to_have_count(1)
            file_card = assistant_msg.locator(".file-card").first
            await expect(file_card).to_contain_text("report.txt")

            href = await file_card.locator("a").first.get_attribute("href")
            assert href and href.startswith("/api/workspace/file?path=")
            dl = await page.request.get(f"{web.base_url}{href}")
            assert dl.status == 200
            assert await dl.text() == "weekly-report-content-ok\n"
            assert dl.headers.get("x-content-type-options") == "nosniff"

            # 整页刷新后 Cookie 保持登录，历史消息与出站附件卡片完整还原
            await page.reload(wait_until="domcontentloaded")
            await expect(page.locator("#loginOverlay")).not_to_have_class("login-overlay open")
            reloaded_msg = page.locator("#chat .msg.assistant").last
            await expect(reloaded_msg.locator(".bubble")).to_contain_text("周报附件")
            await expect(reloaded_msg.locator(".file-card").first).to_contain_text("report.txt")
            audit.assert_clean()
    finally:
        await runtime.aclose(timeout=3.0)
        await mock_llm.aclose()


# 旅程 2：底部模型胶囊热切 + 设置弹窗纯网页无 Telegram Token 保存值班参数 -> 刷新后均持久化生效
async def test_playwright_model_quick_switch_and_web_only_watchman_settings_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    mock_llm = MockOpenAISSEServer("sk-e2e-alpha", lambda _p: Response(openai_text_sse("ok"), media_type="text/event-stream"))
    llm_base = await mock_llm.start()

    data_root = tmp_path / "data"
    extra = (
        "\nmodel secondary {\n"
        f"  base_url {llm_base}\n"
        "  model beta-model\n"
        "  api_key sk-e2e-beta\n"
        "}\n"
    )
    _write_models_dsl(data_root, llm_base, extra_models=extra)
    tg_cfg_path = data_root / "config" / "telegram.json"

    app = await build_app(
        data_root=data_root, config_root=REPO_ROOT / "config", user_config_dir=data_root / "config",
        project_root=REPO_ROOT, auto_consolidate=False, auto_compact=False,
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0, proactive_enabled=True, telegram_config_path=tg_cfg_path)
    runtime.register_channel(web)
    await runtime.start()

    try:
        async with _open_browser_page() as (page, audit):
            await page.goto(web.base_url, wait_until="domcontentloaded")
            await expect(page.locator("#modelPillLabel")).to_have_text("alpha-model")

            # 模型胶囊热切 secondary -> beta-model
            await page.click("#btnModelQuick")
            await expect(page.locator("#modelQuickPopover")).not_to_have_class("model-quick-popover hidden")
            await page.locator("#modelQuickList .model-quick-item", has_text="secondary").click()
            await expect(page.locator("#modelPillLabel")).to_have_text("beta-model")

            # 设置弹窗 -> 值班与 Telegram（留空 Bot Token，纯网页保存值班策略）
            await page.click("#btnSettings")
            await expect(page.locator("#modal")).to_have_class("modal-backdrop open")
            await page.click('#modalTabs .tab-btn[data-tab="telegram"]')
            await expect(page.locator("#tgWatchMaxWakesInput")).to_be_visible()
            await page.fill("#tgWatchIntervalInput", "300")
            await page.fill("#tgWatchMaxWakesInput", "7")
            await page.click("#btnTgSave")
            await expect(page.locator("#tgMsg")).to_have_class("setup-msg ok")

            # 整页刷新后核验模型与值班参数双双持久化
            await page.reload(wait_until="domcontentloaded")
            await expect(page.locator("#modelPillLabel")).to_have_text("beta-model")
            await page.click("#btnSettings")
            await page.click('#modalTabs .tab-btn[data-tab="telegram"]')
            await expect(page.locator("#tgWatchIntervalInput")).to_have_value("300")
            await expect(page.locator("#tgWatchMaxWakesInput")).to_have_value("7")
            audit.assert_clean()
    finally:
        await runtime.aclose(timeout=3.0)
        await mock_llm.aclose()


# 旅程 3：右侧工作台三 Tab（值班 / 记忆 / 用量）切换 + SSE 实时 Toast 与主动推送 + 主题切换刷新持久化
async def test_playwright_workbench_3_tabs_sse_live_updates_and_theme_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    mock_llm = MockOpenAISSEServer("sk-e2e-alpha", lambda _p: Response(openai_text_sse("收到"), media_type="text/event-stream"))
    llm_base = await mock_llm.start()

    data_root = tmp_path / "data"
    _write_models_dsl(data_root, llm_base, api="openai-reasoning")
    watch_dir = data_root / "workspace" / "watch"
    watch_dir.mkdir(parents=True, exist_ok=True)
    (watch_dir / "WATCH.md").write_text("# 嘱托\n- 留意周五论文评审截止日\n", encoding="utf-8")
    mem_dir = data_root / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "MEMORY.md").write_text("# 长期记忆\n## 偏好\n- 偏好简洁架构与零构建前端\n", encoding="utf-8")

    app = await build_app(
        data_root=data_root, config_root=REPO_ROOT / "config", user_config_dir=data_root / "config",
        project_root=REPO_ROOT, auto_consolidate=False, auto_compact=False,
    )
    await app.state.append_turn(
        "web",
        "记录一次用量测试",
        "好的，已记录。",
        trace={
            "model": "alpha-model",
            "llm_calls": 1,
            "prompt_tokens": 120,
            "cached_tokens": 40,
            "completion_tokens": 30,
            "total_ms": 85.0,
        },
    )
    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0, proactive_enabled=True)
    runtime.register_channel(web)
    await runtime.start()

    try:
        async with _open_browser_page() as (page, audit):
            await page.goto(web.base_url, wait_until="domcontentloaded")
            await expect(page.locator("#statusDot")).to_have_class("status-dot ok")
            assert await wait_until(lambda: int(web.status_snapshot()["active_sse_streams"]) >= 1, timeout=5.0)

            # 右栏三 Tab 切换：值班 -> 记忆 -> 用量
            await page.click("#btnWorkbenchWatch")
            await expect(page.locator("#wb-watch")).to_be_visible()
            await expect(page.locator("#watchInstructionsInput")).to_have_value("# 嘱托\n- 留意周五论文评审截止日\n")

            await page.click('.wb-tab-btn[data-wb-tab="memory"]')
            await expect(page.locator("#wb-memory")).to_be_visible()
            await expect(page.locator("#memoryCards")).to_contain_text("偏好简洁架构与零构建前端")

            await page.click('.wb-tab-btn[data-wb-tab="usage"]')
            await expect(page.locator("#wb-usage")).to_be_visible()
            await expect(page.locator("#wbUsageKpis")).to_contain_text("1")

            # SSE 实时 Toast（后台任务完成）+ 主动推送消息落入对话流
            await runtime.bus.publish(
                BackgroundTaskCompleted(
                    execution_id=1,
                    chat_id="web",
                    command="pytest -q",
                    status="completed",
                    exit_code=0,
                    duration_ms=120.0,
                    output_tail="all green",
                )
            )
            await expect(page.locator("#toastStack .toast-card").last).to_contain_text("后台任务已完成")
            await expect(page.locator("#toastStack .toast-card").last).to_contain_text("退出码 0")

            await app.state.append_message("web", "assistant", "【主动提醒】周五论文评审将于今晚 20:00 截止。")
            await runtime.bus.publish(StateChanged(scope="messages", chat_id="web", detail="proactive:reminder"))
            await expect(page.locator("#chat")).to_contain_text("周五论文评审将于今晚 20:00 截止")

            # 主题切换 moss-dark 并验证整页刷新持久化
            await page.click("#btnOpenThemePopover")
            await page.click('[data-theme-pick="moss-dark"]')
            await expect(page.locator("html")).to_have_attribute("data-theme", "moss-dark")
            await page.reload(wait_until="domcontentloaded")
            await expect(page.locator("html")).to_have_attribute("data-theme", "moss-dark")
            audit.assert_clean()
    finally:
        await runtime.aclose(timeout=3.0)
        await mock_llm.aclose()


# 旅程 4：68 条长会话分页加载与虚拟化滚动 + 390x844 移动抽屉无横向溢出
async def test_playwright_long_history_pagination_virtualization_and_mobile_drawer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_env(monkeypatch)
    mock_llm = MockOpenAISSEServer("sk-e2e-alpha", lambda _p: Response(openai_text_sse("ok"), media_type="text/event-stream"))
    llm_base = await mock_llm.start()
    data_root = tmp_path / "data"
    _write_models_dsl(data_root, llm_base, api="openai-reasoning")

    app = await build_app(
        data_root=data_root, config_root=REPO_ROOT / "config", user_config_dir=data_root / "config",
        project_root=REPO_ROOT, auto_consolidate=False, auto_compact=False,
    )
    for idx in range(1, 35):
        await app.state.append_turn("web", f"第 {idx} 轮提问：长会话分页验证", f"第 {idx} 轮回复：虚拟化滚动正常。")

    runtime = AssistantRuntime(app, start_scheduler=False, start_watchman=False, start_idle_consolidator=False)
    web = WebChannel(runtime, host="127.0.0.1", port=0)
    runtime.register_channel(web)
    await runtime.start()

    try:
        # 1) 桌面端：首屏 40 条 -> 点击加载更早消息 -> 68 条全载入并触发 content-visibility 虚拟化 + 上滚/回底胶囊
        async with _open_browser_page(viewport=(1440, 900)) as (page, audit):
            await page.goto(web.base_url, wait_until="domcontentloaded")
            await expect(page.locator("#chat .msg")).to_have_count(40)
            load_more = page.locator("#btnLoadMoreHistory")
            await expect(load_more).to_be_visible()
            await load_more.click()
            await expect(page.locator("#chat .msg")).to_have_count(68)
            assert await page.locator("#chat .msg.msg-virtualized").count() >= 20

            await page.evaluate("() => { const c = document.getElementById('chat'); c.scrollTop = 0; c.dispatchEvent(new Event('scroll')); }")
            await expect(page.locator("#btnScrollBottom")).to_be_visible()
            await page.click("#btnScrollBottom")
            await expect(page.locator("#btnScrollBottom")).to_be_hidden()
            audit.assert_clean()

        # 2) 移动端 390x844：抽屉展开/遮罩关闭且全程零横向溢出
        async with _open_browser_page(viewport=(390, 844)) as (mobile, m_audit):
            await mobile.goto(web.base_url, wait_until="domcontentloaded")
            await expect(mobile.locator("#chat .msg")).to_have_count(40)
            assert await mobile.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")

            await mobile.click("#btnExpandLeft")
            await expect(mobile.locator("#leftRail")).to_have_class("left-rail mobile-open")
            await expect(mobile.locator("#mobileMask")).to_have_class("mobile-mask open")
            assert await mobile.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")

            await mobile.click("#btnCollapseLeft")
            await expect(mobile.locator("#leftRail")).not_to_have_class("left-rail mobile-open")
            await expect(mobile.locator("#mobileMask")).not_to_have_class("mobile-mask open")

            await mobile.click("#btnExpandLeft")
            await expect(mobile.locator("#leftRail")).to_have_class("left-rail mobile-open")
            await mobile.keyboard.press("Escape")
            await expect(mobile.locator("#leftRail")).not_to_have_class("left-rail mobile-open")
            await expect(mobile.locator("#mobileMask")).not_to_have_class("mobile-mask open")
            m_audit.assert_clean()
    finally:
        await runtime.aclose(timeout=3.0)
        await mock_llm.aclose()
