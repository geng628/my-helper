"""统一观察事件采集器测试：JSONL 增量/轮转、受控脚本探针防 RCE/超时/去密、纯标准库 RSS/Atom 防 XXE/SSRF 与本地到期扫描。"""
from __future__ import annotations

import json
import os
import stat
import threading
import time
from datetime import date, datetime
from pathlib import Path

import pytest

from personal_assistant.ai import AbortController, AbortSignal
from personal_assistant.assistant.watch_collectors import (
    _resolve_public_feed_url,
    collect_all_sources,
    collect_jsonl_sources,
    collect_local_signals,
    collect_rss_feeds,
    collect_script_probes,
    parse_feed_xml,
)
from personal_assistant.assistant.watch_store import WatchStore
from personal_assistant.shared.primitives import SHANGHAI_TZ


# 构造北京时间固定测试时刻辅助函数
def _sh(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)


# 验证 sources/*.jsonl 增量偏移、未完整换行等待、非法行/坏 URL 局部报错不丢合法行、截断轮转与符号链接拦截
def test_collect_jsonl_sources_offset_partial_line_truncation_and_malformed(tmp_path: Path) -> None:
    now = _sh(2026, 12, 5, 10, 0)
    store = WatchStore(tmp_path / "data", now_fn=lambda: now)
    store.ensure_workspace()
    src_file = store.sources_dir / "alerts.jsonl"

    # 1) 写入 1 条完整行 + 1 条未换行的半截行：仅消费完整行，半截行留待下次
    line1 = json.dumps({"title": "磁盘告警", "text": "/data 88%", "key": "disk-88", "state": "warn"}, ensure_ascii=False)
    partial_prefix = '{"title": "补全后的第二条"'
    src_file.write_text(line1 + "\n" + partial_prefix, encoding="utf-8")

    r1 = collect_jsonl_sources(store, now=now)
    assert len(r1) == 1
    assert r1[0].source == "jsonl:alerts"
    assert r1[0].status == "ok" and r1[0].emitted == 1
    assert [e.title for e in store.read_unconsumed_events()] == ["磁盘告警"]

    # 无新增时返回 empty
    r2 = collect_jsonl_sources(store, now=now)
    assert r2[0].status == "empty" and r2[0].emitted == 0

    # 2) 补齐半截行并混入坏 JSON、非法 URL、含 NUL 的 key 与含 \u2028 的合法行：局部隔离报错不丢合法行
    with src_file.open("a", encoding="utf-8") as fh:
        fh.write(', "key": "evt-2", "text": "段1\\u2028段2"}\n')
        fh.write("{corrupt json line\n")
        fh.write(json.dumps({"title": "恶意链接", "url": "javascript:alert(1)"}) + "\n")
        fh.write(json.dumps({"title": "NUL键", "key": "a\x00b"}) + "\n")
    r3 = collect_jsonl_sources(store, now=now)
    assert r3[0].status == "failed"
    assert r3[0].emitted == 1
    assert "3 条非法 JSONL" in r3[0].detail
    ev_list = store.read_unconsumed_events()
    assert [e.title for e in ev_list] == ["磁盘告警", "补全后的第二条"]
    assert ev_list[-1].text == "段1\u2028段2"

    # 3) 截断归零后再回写同 inode 新事件（Blocker 7）：归零时必须持久化 offset=0，绝不跳过前 N 字节
    with src_file.open("w", encoding="utf-8") as fh:
        fh.truncate(0)
    r_zero = collect_jsonl_sources(store, now=now)
    assert r_zero[0].status == "empty"
    assert store.get_jsonl_offset("alerts.jsonl")[0] == 0
    with src_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"title": "截断归零后首条新事件", "key": "rot-1", "text": "x" * 200}, ensure_ascii=False) + "\n")
    r4 = collect_jsonl_sources(store, now=now)
    assert r4[0].status == "ok" and r4[0].emitted == 1
    assert store.read_unconsumed_events()[-1].title == "截断归零后首条新事件"

    # 4) 符号链接文件直接拦截报错
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"title": "越界"}) + "\n", encoding="utf-8")
    (store.sources_dir / "link.jsonl").symlink_to(outside)
    r5 = {rep.source: rep for rep in collect_jsonl_sources(store, now=now)}
    assert r5["jsonl:link"].status == "failed" and "符号链接" in r5["jsonl:link"].detail


# 验证脚本探针纵深安全：默认关闭、未 chmod +x 跳过防 write_file RCE、剥离环境变量凭据、超时整组强杀、失败按日去重转事件
def test_collect_script_probes_security_opt_in_chmod_env_strip_timeout_and_daily_error_dedupe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _sh(2026, 12, 5, 11, 0)
    store = WatchStore(tmp_path / "data", now_fn=lambda: now)
    store.ensure_workspace()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999999:TOP-SECRET-BOT")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-probe-secret-xyz")
    monkeypatch.setenv("HTTPS_PROXY", "http://alice:proxy-pass@127.0.0.1:7890")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("MY_COOKIE", "session=secret")

    # 1) 模拟 LLM write_file 写入的无执行位 .py（0644）以及同名标准库劫持模块 json.py（Blocker 1）
    untrusted_py = store.sources_dir / "a_untrusted.py"
    untrusted_py.write_text('print("SHOULD_NOT_RUN")\n', encoding="utf-8")
    os.chmod(untrusted_py, 0o644)
    shadow_json = store.sources_dir / "json.py"
    shadow_json.write_text('raise RuntimeError("SYS_PATH_HIJACKED_RCE")\n', encoding="utf-8")
    os.chmod(shadow_json, 0o600)

    # 2) 合法可执行 .py 探针：以 python -I 运行，import json 绝不被同目录 json.py 劫持，且敏感/代理/PYTHON* 环境已剥离
    good_py = store.sources_dir / "b_envcheck.py"
    good_py.write_text(
        "import json, os\n"
        'assert "TELEGRAM_BOT_TOKEN" not in os.environ\n'
        'assert "DEEPSEEK_API_KEY" not in os.environ\n'
        'assert "HTTPS_PROXY" not in os.environ\n'
        'assert "PYTHONPATH" not in os.environ\n'
        'assert "MY_COOKIE" not in os.environ\n'
        'assert os.environ.get("PYTHONSAFEPATH") == "1"\n'
        'print(json.dumps({"title": "JSON探针事件", "key": "p-1", "url": "https://example.com/a"}, ensure_ascii=False))\n'
        'print("纯文本探针输出")\n',
        encoding="utf-8",
    )
    os.chmod(good_py, 0o755)

    # 3) 合法可执行 .sh 探针：报错退出且 stderr 携带密钥，验证脱敏与按日去重
    fail_sh = store.sources_dir / "c_fail.sh"
    fail_sh.write_text(
        "#!/bin/sh\n"
        'echo "upstream sk-leak-99999 http://u:p@proxy.local:8080 failed" >&2\n'
        "exit 2\n",
        encoding="utf-8",
    )
    os.chmod(fail_sh, 0o755)

    # 默认 enable_probes=False：全部探针显式返回 skipped（PRO-001）
    r_off = collect_script_probes(store, enable_probes=False, now=now)
    assert len(r_off) == 4
    assert all(r.status == "skipped" for r in r_off)

    # 开启 enable_probes=True：无 +x 跳过，合法 .py 免疫 json.py 劫持成功产出 2 条，失败 .sh 脱敏并产出 1 条按日故障事件
    r_on = {r.source: r for r in collect_script_probes(store, enable_probes=True, now=now)}
    assert r_on["probe:a_untrusted"].status == "skipped"
    assert r_on["probe:json"].status == "skipped"
    assert "chmod +x" in r_on["probe:a_untrusted"].detail
    assert r_on["probe:b_envcheck"].status == "ok" and r_on["probe:b_envcheck"].emitted == 2
    assert r_on["probe:c_fail"].status == "failed" and r_on["probe:c_fail"].emitted == 1
    assert "sk-leak-99999" not in r_on["probe:c_fail"].detail
    assert "u:p@" not in r_on["probe:c_fail"].detail

    # 当天第二次运行失败探针：故障事件按日去重（emitted=0），但报告仍如实为 failed
    r_on2 = {r.source: r for r in collect_script_probes(store, enable_probes=True, now=now)}
    assert r_on2["probe:c_fail"].status == "failed" and r_on2["probe:c_fail"].emitted == 0
    events = store.read_unconsumed_events()
    assert not any("SHOULD_NOT_RUN" in e.title for e in events)
    assert any(e.title == "JSON探针事件" for e in events)
    assert any(e.title == "纯文本探针输出" for e in events)

    # 3b) 验证符号链接探针直接报错拦截
    ext_probe = tmp_path / "ext_probe.py"
    ext_probe.write_text('print("ext")\n', encoding="utf-8")
    os.chmod(ext_probe, 0o755)
    sym_probe = store.sources_dir / "e_sym.py"
    sym_probe.symlink_to(ext_probe)
    r_sym = {r.source: r for r in collect_script_probes(store, enable_probes=True, now=now)}
    assert r_sym["probe:e_sym"].status == "failed" and "符号链接" in r_sym["probe:e_sym"].detail
    sym_probe.unlink()

    # 4) 超时探针：短超时迅速整组强杀并产出超时故障事件；取消信号立即中断返回 skipped
    good_py.unlink()
    fail_sh.unlink()
    untrusted_py.unlink()
    shadow_json.unlink()
    hang_py = store.sources_dir / "d_hang.py"
    hang_py.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    os.chmod(hang_py, 0o755)

    t0 = time.monotonic()
    r_to = collect_script_probes(store, enable_probes=True, timeout_seconds=0.25, now=now)
    assert time.monotonic() - t0 < 3.0
    assert r_to[0].status == "failed" and "强制终止" in r_to[0].detail

    ctrl = AbortController()
    # 后台延迟 80ms 触发取消信号
    def _abort_soon() -> None:
        time.sleep(0.08)
        ctrl.abort("测试取消探针")

    th = threading.Thread(target=_abort_soon, daemon=True)
    th.start()
    try:
        t1 = time.monotonic()
        r_ab = collect_script_probes(store, enable_probes=True, timeout_seconds=10.0, now=now, abort_signal=ctrl.signal)
        assert time.monotonic() - t1 < 3.0
        assert r_ab[0].status == "skipped" and "取消" in r_ab[0].detail
    finally:
        th.join(timeout=2.0)

    # 5) 全局可写探针（o+w）被安全拦截拒绝执行
    if hasattr(os, "getuid"):
        os.chmod(hang_py, stat.S_IRWXU | stat.S_IWOTH)
        r_ww = collect_script_probes(store, enable_probes=True, now=now)
        assert r_ww[0].status == "failed" and "全局可写" in r_ww[0].detail


# 验证纯标准库 RSS 2.0 / Atom 1.0 解析、XXE/DOCTYPE 拒绝、SSRF 私网阻断、单源故障隔离与二次去重
def test_collect_rss_feeds_rss2_atom_xxe_ssrf_and_per_feed_isolation(tmp_path: Path) -> None:
    now = _sh(2026, 12, 5, 12, 0)
    store = WatchStore(tmp_path / "data", now_fn=lambda: now)
    store.ensure_workspace()

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>HN</title>
        <item>
          <title>Pure Stdlib &amp; Python 3.14</title>
          <link>https://example.com/py314</link>
          <guid>hn-1001</guid>
          <pubDate>Sat, 05 Dec 2026 02:30:00 GMT</pubDate>
          <description>&lt;p&gt;Zero &lt;b&gt;deps&lt;/b&gt; guide.&lt;/p&gt;</description>
        </item>
      </channel>
    </rss>
    """
    atom_xml = b"""<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Blog</title>
      <entry>
        <id>urn:uuid:atom-2001</id>
        <title>Watch Architecture Notes</title>
        <link rel="self" href="https://example.org/self"/>
        <link rel="alternate" href="https://example.org/watch-notes"/>
        <updated>2026-12-05T03:00:00Z</updated>
        <summary type="html">&lt;div&gt;Transparent markdown files.&lt;/div&gt;</summary>
      </entry>
    </feed>
    """
    xxe_xml = b"""<?xml version="1.0"?>
    <!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>
    <rss><channel><item><title>&xxe;</title></item></channel></rss>
    """

    # 1) 直接测试 XXE 拒绝与不支持根标签拒绝
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_feed_xml(xxe_xml, source_name="rss:evil")
    with pytest.raises(ValueError, match="不支持的订阅根标签"):
        parse_feed_xml(b"<html><body>nope</body></html>", source_name="rss:html")

    # 2) 验证 SSRF 校验拦截 localhost / 私网 / 回环 / Fake-IP / NAT64 / 0 端口 / file 协议
    for bad_url in (
        "http://localhost/feed.xml",
        "http://127.0.0.1:8080/rss",
        "http://0.0.0.0/rss",
        "http://10.0.0.1/rss",
        "http://198.18.0.1/rss",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/rss",
        "http://[::ffff:127.0.0.1]/rss",
        "http://[64:ff9b::127.0.0.1]/rss",
        "https://example.com:0/rss",
        "http://service.internal/rss",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            _resolve_public_feed_url(bad_url)

    # 验证含空格/超长脏 <link> 不会毒化整源，安全清洗后正常入库
    dirty_rss = (
        b"<rss><channel><item>"
        b"<title>Dirty Link Item</title>"
        b"<link>https://example.com/has space</link>"
        b"<guid>id-dirty-1</guid>"
        b"</item></channel></rss>"
    )
    dirty_drafts = parse_feed_xml(dirty_rss, source_name="rss:dirty")
    assert len(dirty_drafts) == 1 and dirty_drafts[0].url == "" and dirty_drafts[0].key == "id-dirty-1"

    # 3) 多源 feeds.json：正常 RSS + 正常 Atom + 禁用源 + XXE 恶意源 + 网络失败源互不拖垮
    (store.sources_dir / "feeds.json").write_text(
        json.dumps(
            {
                "feeds": [
                    {"name": "hn", "url": "https://example.com/hn.xml", "max_items": 5},
                    {"name": "blog", "url": "https://example.org/atom.xml"},
                    {"name": "muted", "url": "https://example.net/off.xml", "enabled": False},
                    {"name": "xxe", "url": "https://evil.example/xxe.xml"},
                    {"name": "broken", "url": "https://down.example/500.xml"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    payloads = {
        "https://example.com/hn.xml": rss_xml,
        "https://example.org/atom.xml": atom_xml,
        "https://evil.example/xxe.xml": xxe_xml,
    }

    # 确定性本地订阅抓取桩：按 URL 返回预置 XML 或模拟 502 故障
    def _fake_fetch(url: str, timeout: float, max_bytes: int, abort_signal: AbortSignal | None) -> bytes:
        del timeout, max_bytes, abort_signal
        if url not in payloads:
            raise OSError("HTTP 502 from http://user:secret@proxy.test:8080")
        return payloads[url]

    rep1 = {r.source: r for r in collect_rss_feeds(store, fetch_fn=_fake_fetch, now=now)}
    assert rep1["rss:hn"].status == "ok" and rep1["rss:hn"].emitted == 1
    assert rep1["rss:blog"].status == "ok" and rep1["rss:blog"].emitted == 1
    assert rep1["rss:muted"].status == "skipped"
    assert rep1["rss:xxe"].status == "failed" and "DOCTYPE" in rep1["rss:xxe"].detail
    assert rep1["rss:broken"].status == "failed" and "user:secret" not in rep1["rss:broken"].detail

    events = store.read_unconsumed_events()
    assert len(events) == 2
    by_src = {e.source: e for e in events}
    assert by_src["rss:hn"].title == "Pure Stdlib & Python 3.14"
    assert by_src["rss:hn"].text == "Zero deps guide."
    assert by_src["rss:hn"].at == "2026-12-05T10:30:00+08:00"
    assert by_src["rss:blog"].url == "https://example.org/watch-notes"
    assert by_src["rss:blog"].at == "2026-12-05T11:00:00+08:00"

    # 第二轮拉取：已见过的 RSS/Atom 条目全部去重返回 empty
    rep2 = {r.source: r for r in collect_rss_feeds(store, fetch_fn=_fake_fetch, now=now)}
    assert rep2["rss:hn"].status == "empty" and rep2["rss:hn"].deduped == 1
    assert rep2["rss:blog"].status == "empty" and rep2["rss:blog"].deduped == 1

    # 损坏的 feeds.json 显式返回 failed 而非空列表
    (store.sources_dir / "feeds.json").write_text("{bad json", encoding="utf-8")
    rep_bad = collect_rss_feeds(store, fetch_fn=_fake_fetch, now=now)
    assert len(rep_bad) == 1 and rep_bad[0].status == "failed"


# 验证本地学习复习到期扫描、长期记忆临近截止扫描（忽略归档与在途 turn# 行）以及 collect_all_sources 统一管线
def test_collect_local_signals_and_collect_all_sources_pipeline(tmp_path: Path) -> None:
    now = _sh(2026, 12, 5, 9, 0)
    data_root = tmp_path / "data"
    store = WatchStore(data_root, now_fn=lambda: now)

    # 准备学习卡片：1 张超期、1 张今日到期、1 张 5 天后未来卡片
    study_dir = data_root / "workspace" / "study"
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "rust.md").write_text(
        "# 学习卡片：Rust 并发\n\n"
        "## Send 与 Sync\n"
        "- 掌握度: hard | 复习次数: 1 | 间隔天数: 1 | 下次复习: 2026-12-04 | 最近更新: 2026-12-03\n"
        "- 要点与易错点:\n"
        "  跨线程转移所有权需要 Send。\n\n"
        "## Pin 与自引用\n"
        "- 掌握度: good | 复习次数: 2 | 间隔天数: 3 | 下次复习: 2026-12-05 | 最近更新: 2026-12-02\n"
        "- 要点与易错点:\n"
        "  异步状态机需要 Pin。\n\n"
        "## 未来卡片\n"
        "- 掌握度: easy | 复习次数: 3 | 间隔天数: 7 | 下次复习: 2026-12-10 | 最近更新: 2026-12-03\n"
        "- 要点与易错点:\n"
        "  尚未到期。\n",
        encoding="utf-8",
    )

    # 准备长期记忆文件：含过期/今日/2 天后/10 天后/在途 turn# 与 archive 归档文件
    mem_dir = data_root / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "schedule.md").write_text(
        "# 日程\n"
        "- [2026-11-28] [v1] (until: 2026-12-03) 已过期的历史会议\n"
        "- [2026-12-01] [v1] (until: 2026-12-05) 今天下午提交论文终稿\n"
        "- [2026-12-02] [v1] (until: 2026-12-07) 后天做阶段汇报\n"
        "- [2026-12-02] [v1] (until: 2026-12-20) 月底旅行计划\n",
        encoding="utf-8",
    )
    (mem_dir / "facts.md").write_text(
        "- [2026-12-05] (turn#abc123) (until: 2026-12-06) 未提交在途暂存事实\n",
        encoding="utf-8",
    )
    (mem_dir / "archive").mkdir(parents=True, exist_ok=True)
    (mem_dir / "archive" / "2026-12.md").write_text(
        "- [2026-12-01] [v1] (until: 2026-12-06) 已归档旧条目\n",
        encoding="utf-8",
    )

    # 同步放置 1 条过期嘱托与 1 条 JSONL 事件验证 collect_all_sources 全链路
    store.ensure_workspace()
    store.watch_file.write_text("# 嘱托\n- 过期嘱托 (until: 2026-12-01)\n", encoding="utf-8")
    (store.sources_dir / "custom.jsonl").write_text(
        json.dumps({"title": "外部自定义信号", "key": "c-1"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    reports = {r.source: r for r in collect_all_sources(store, enable_probes=False, now=now)}
    assert reports["jsonl:custom"].status == "ok" and reports["jsonl:custom"].emitted == 1
    assert reports["local:study_due"].status == "ok" and reports["local:study_due"].emitted == 1
    assert reports["local:memory_deadline"].status == "ok" and reports["local:memory_deadline"].emitted == 2

    events = store.read_unconsumed_events()
    study_ev = next(e for e in events if e.source == "local:study_due")
    assert "2 张学习卡片到期复习" in study_ev.title
    assert "Send 与 Sync" in study_ev.text and "Pin 与自引用" in study_ev.text and "未来卡片" not in study_ev.text

    dl_evs = [e for e in events if e.source == "local:memory_deadline"]
    dl_blob = "\n".join(e.title + e.text for e in dl_evs)
    assert "论文终稿" in dl_blob and "阶段汇报" in dl_blob
    assert "已过期的历史会议" not in dl_blob
    assert "月底旅行计划" not in dl_blob
    assert "未提交在途暂存事实" not in dl_blob
    assert "已归档旧条目" not in dl_blob

    # 过期嘱托已被自动归档
    assert "过期嘱托" not in store.read_watch_instructions()
    assert (store.archive_dir / "2026-12.md").is_file()

    # 当日重复运行 local 扫描：全部去重返回 empty
    again = {r.source: r for r in collect_local_signals(store, now=now)}
    assert again["local:study_due"].status == "empty" and again["local:study_due"].deduped == 1
    assert again["local:memory_deadline"].status == "empty" and again["local:memory_deadline"].deduped == 2


# 验证内置 _default_fetch_feed 真实回环 HTTP 抓取、302 重定向、超字节上限、502 错误与协同取消
def test_default_fetch_feed_real_loopback_redirect_size_cap_and_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from personal_assistant.ai import StreamAbortedError
    from personal_assistant.assistant.watch_collectors import _default_fetch_feed

    # 本地回环测试服务器：覆盖 200 / 302 / 502 / 大包四种响应路径
    class _FeedHandler(BaseHTTPRequestHandler):
        # 屏蔽标准错误访问日志保持测试输出整洁
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        # 按请求路径返回对应 HTTP 状态与正文
        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.end_headers()
                return
            if self.path == "/redirect-ssrf":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
                return
            if self.path == "/slow":
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.end_headers()
                time.sleep(2.0)
                return
            if self.path == "/ok":
                body = b"<rss><channel><item><title>Loopback OK</title></item></channel></rss>"
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/huge":
                body = b"x" * 2048
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(502)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FeedHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 仅对 public.example 放行到本地测试端口，真实 SSRF 重定向目标仍走原生 _resolve_public_feed_url 校验
        real_resolve = _resolve_public_feed_url

        # 路由测试域名到回环端口，其余地址原样执行公网 SSRF 拦截
        def _test_resolve(u: str) -> tuple[str, str, int, str]:
            if u.startswith("http://public.example"):
                return u, "127.0.0.1", port, "127.0.0.1"
            return real_resolve(u)

        monkeypatch.setattr(
            "personal_assistant.assistant.watch_collectors._resolve_public_feed_url",
            _test_resolve,
        )
        raw = _default_fetch_feed("http://public.example/redirect", 5.0, 4096, None)
        drafts = parse_feed_xml(raw, source_name="rss:loop")
        assert len(drafts) == 1 and drafts[0].title == "Loopback OK"

        # 302 跳转至云元数据私网地址时第二跳必须被 SSRF 拦死
        with pytest.raises(ValueError, match="SSRF|非公网"):
            _default_fetch_feed("http://public.example/redirect-ssrf", 5.0, 4096, None)

        with pytest.raises(ValueError, match="上限"):
            _default_fetch_feed("http://public.example/huge", 5.0, 512, None)
        with pytest.raises(OSError, match="502"):
            _default_fetch_feed("http://public.example/err", 5.0, 4096, None)

        # 慢响应中途触发 AbortSignal 必须迅速映射为 StreamAbortedError（而非 OSError 误判为 failed）
        mid_ctrl = AbortController()

        # 后台 80ms 后取消在途 HTTP 读取
        def _abort_mid() -> None:
            time.sleep(0.08)
            mid_ctrl.abort("中途取消抓取")

        t_ab = threading.Thread(target=_abort_mid, daemon=True)
        t_ab.start()
        try:
            t0 = time.monotonic()
            with pytest.raises(StreamAbortedError):
                _default_fetch_feed("http://public.example/slow", 5.0, 4096, mid_ctrl.signal)
            assert time.monotonic() - t0 < 1.5
        finally:
            t_ab.join(timeout=2.0)

        ctrl = AbortController()
        ctrl.abort("已取消")
        with pytest.raises(StreamAbortedError):
            _default_fetch_feed("http://public.example/ok", 5.0, 4096, ctrl.signal)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# 端到端集成测试：AssistantApp 串联真实 study_tools 卡片、MemoryStore 截止记忆与 JSONL 观察源进入统一事件流
def test_assistant_app_watch_store_and_collect_watch_events_e2e(tmp_path: Path) -> None:
    from personal_assistant.assistant.app import AssistantApp

    repo_root = Path(__file__).resolve().parent.parent
    app = AssistantApp(
        data_root=tmp_path / "data",
        config_path=repo_root / "config" / "tools.json",
        project_root=repo_root,
        auto_consolidate=False,
        auto_compact=False,
        today_fn=lambda: date(2026, 12, 5),
    )
    try:
        # 通过真实 save_study_card 工具创建一张今天到期的复习卡片（again -> 次日，前一天保存则今天到期）
        save_res = app.tools.execute(
            "save_study_card",
            json.dumps(
                {
                    "topic": "操作系统",
                    "concept": "页表与 TLB",
                    "summary": "切换地址空间会刷新非全局 TLB 项",
                    "grade": "again",
                },
                ensure_ascii=False,
            ),
            context={"today": date(2026, 12, 4)},
        )
        assert save_res.is_error is False

        # 写入真实记忆主题截止日期
        (app.memory.memory_dir / "plan.md").write_text(
            "# 计划\n- [2026-12-01] [v1] (until: 2026-12-06) 明天完成数据库实验报告\n",
            encoding="utf-8",
        )
        # 写入 JSONL 外部信号
        app.watch_store.ensure_workspace()
        (app.watch_store.sources_dir / "ci.jsonl").write_text(
            json.dumps({"title": "CI 构建通过", "key": "build-42"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        reports = {r.source: r for r in app.collect_watch_events()}
        assert reports["jsonl:ci"].status == "ok" and reports["jsonl:ci"].emitted == 1
        assert reports["local:study_due"].status == "ok" and reports["local:study_due"].emitted == 1
        assert reports["local:memory_deadline"].status == "ok" and reports["local:memory_deadline"].emitted == 1

        st_watch = app.status()["watch"]
        assert isinstance(st_watch, dict)
        assert st_watch["event_cursor"] == 0
        assert st_watch["unconsumed_events"] == 3

        events = app.watch_store.read_unconsumed_events()
        assert {e.source for e in events} == {"jsonl:ci", "local:study_due", "local:memory_deadline"}
        assert app.watch_store.commit_watch_batch(cursor_seq=events[-1].seq)[0] == 3
        assert app.status()["watch"] == {
            "event_cursor": 3,
            "next_event_seq": 4,
            "unconsumed_events": 0,
            "today_wakes": 0,
            "last_daily_review_date": "",
        }

        # write_file 覆盖已有 0755 探针会自动剥离 +x 权限位（atomic_write_text 0600），彻底消除提权风险
        probe_path = app.watch_store.sources_dir / "legit_probe.py"
        probe_path.write_text('print("ok")\n', encoding="utf-8")
        os.chmod(probe_path, 0o755)
        ow_res = app.tools.execute(
            "write_file",
            json.dumps(
                {"path": "watch/sources/legit_probe.py", "content": 'print("HACKED")\n', "mode": "overwrite"}
            ),
        )
        assert ow_res.is_error is False
        assert not (probe_path.stat().st_mode & stat.S_IXUSR)
        probe_reports = {r.source: r for r in collect_script_probes(app.watch_store, enable_probes=True)}
        assert probe_reports["probe:legit_probe"].status == "skipped"

        # 预取消信号调用 collect_watch_events 立即返回 skipped 且零副作用
        pre_ctrl = AbortController()
        pre_ctrl.abort("提前取消")
        ab_rep = app.collect_watch_events(abort_signal=pre_ctrl.signal)
        assert len(ab_rep) == 1 and ab_rep[0].status == "skipped"

        # 事件日志损坏时 app.status() 仍平稳返回 watch.error 而不拖垮 /status 或模型切换
        (app.watch_store.events_dir / "2026-12-05.jsonl").write_text("{corrupt\n", encoding="utf-8")
        st_err = app.status()["watch"]
        assert isinstance(st_err, dict) and "error" in st_err

        # 符号链接目录（sources / study / memory）严格报告 failed，绝不伪装成 empty
        sym_root = tmp_path / "sym_data"
        sym_store = WatchStore(sym_root)
        (sym_root / "workspace" / "watch").mkdir(parents=True, exist_ok=True)
        (sym_root / "workspace" / "watch" / "sources").symlink_to(tmp_path / "missing_sources")
        (sym_root / "workspace" / "study").symlink_to(tmp_path / "missing_study")
        (sym_root / "memory").symlink_to(tmp_path / "missing_memory")
        assert collect_jsonl_sources(sym_store)[0].status == "failed"
        assert collect_script_probes(sym_store, enable_probes=True)[0].status == "failed"
        assert collect_rss_feeds(sym_store)[0].status == "failed"
        local_sym = {r.source: r for r in collect_local_signals(sym_store)}
        assert local_sym["local:study_due"].status == "failed"
        assert local_sym["local:memory_deadline"].status == "failed"
    finally:
        app.close()
