"""SQLite FTS5 + BM25 检索插件单元测试（TDD）：验证插件加载、中英分词、负例过滤、过期与增量同步。"""
from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.assistant.commands import ToolsConfig
from personal_assistant.ai import NoopModelClient
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.agent.plugins import PluginManager


# 测试插件加载器能从 plugins/ 自动发现 fts5_bm25 检索插件，并受 tools.json 的 retrieval 段开关控制
def test_fts5_plugin_discovery_and_tools_config_toggle(tmp_path: Path) -> None:
    import plugins.fts5_retriever as fts5_mod
    from plugins.fts5_retriever import FTS5Config

    # 确认不再残留未使用的分词重导出，且 FTS5Config 共享数值范围与布尔值校验
    for unused_sym in ("EN_STOPWORDS", "EN_IRREGULAR_LEMMAS", "_normalize_en_word"):
        assert not hasattr(fts5_mod, unused_sym)
    with pytest.raises(ValueError):
        FTS5Config.from_dict({"min_term_coverage": True})
    with pytest.raises(ValueError):
        FTS5Config.from_dict({"min_term_coverage": 1.5})
    with pytest.raises(ValueError):
        FTS5Config.from_dict({"min_bm25_score": -0.1})
    with pytest.raises(ValueError):
        FTS5Config.from_dict({"max_hits_per_file": 0})
    with pytest.raises(ValueError):
        FTS5Config(max_hits_per_file=False)

    repo_root = Path(__file__).resolve().parent.parent
    retrievers = PluginManager.from_entries(["plugins"], repo_root).retrievers
    assert "fts5_bm25" in retrievers

    cfg_path = tmp_path / "tools.json"
    cfg_path.write_text(
        json.dumps(
            {
                "enabled_tools": ["search_markdown"],
                "plugins": ["plugins"],
                "retrieval": {"plugin": "fts5_bm25", "min_term_coverage": 0.25},
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    cfg = ToolsConfig.load(cfg_path, project_root=repo_root)
    active = cfg.build_retriever()
    assert active is not None
    assert getattr(active, "name", "") == "fts5_bm25"

    # 切换为 linear 时回退到内置线性检索（build_retriever 返回 None）
    cfg_linear = tmp_path / "tools_linear.json"
    cfg_linear.write_text(
        json.dumps(
            {
                "enabled_tools": ["search_markdown"],
                "plugins": ["plugins"],
                "retrieval": {"plugin": "linear"},
                "files": {"read_roots": ["data/memory"], "write_root": "data/workspace"},
                "commands": [],
            }
        ),
        encoding="utf-8",
    )
    assert ToolsConfig.load(cfg_linear, project_root=repo_root).build_retriever() is None


# 测试 FTS5 BM25 插件的英文停用词/词干召回、中文双字索引、高相似干扰负例拦截与多文件多样性
def test_fts5_retriever_bm25_ranking_hard_negatives_and_diversity(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    factory = PluginManager.from_entries(["plugins"], repo_root).retrievers["fts5_bm25"]
    retriever = factory({"min_term_coverage": 0.25, "max_hits_per_file": 2})

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)
    (mem_dir / "projects.md").write_text(
        "# 项目备忘\n\n"
        "## Atlas 数据同步服务\n"
        "Atlas 部署在东京机房，监听端口 9092，本地使用 SQLite WAL 模式。\n\n"
        "## Nova 遥测采集器\n"
        "Nova 部署在新加坡机房。\n"
        "Nova 上报接口监听端口为 8443。\n",
        encoding="utf-8",
    )
    (mem_dir / "dialog.md").write_text(
        "# LoCoMo Session 1\n"
        "- [D1:1] Caroline: Yesterday I researched adoption agencies for our family plan.\n"
        "- [D1:2] Melanie: What did you think about the weather this week?\n"
        "- [D1:3] Caroline: It was sunny and warm in the park.\n",
        encoding="utf-8",
    )
    (mem_dir / "rules.md").write_text(
        "# 规则\n"
        "外部命令必须使用固定 argv 数组并设置 shell=False，防止命令注入。\n",
        encoding="utf-8",
    )

    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)

    # 1. 英文疑问句含大量停用词 + 词形变化（research vs researched, agency vs agencies）应精准命中 D1:1
    hits_en = memory.search_hits("What did Caroline research about adoption agency?", limit=3)
    assert hits_en
    assert "[D1:1]" in hits_en[0].snippet

    # 2. 中文具体查询命中正确正文行（而非仅停在章节标题）
    hits_zh = memory.search_hits("Nova 遥测采集器上报端口", limit=3)
    assert hits_zh
    assert "8443" in hits_zh[0].snippet

    # 3. 高相似干扰负例（仅命中一个实体词 Atlas，其余 6 个高信息词全无）应返回空列表
    decoy_hits = memory.search_hits("Atlas Redis 集群密码和哨兵主从切换地址", limit=5)
    assert decoy_hits == []

    # 4. 只读模式（create_dirs=False）下绝不往 data_dir 写入任何 SQLite 索引文件
    created_files = sorted(p.relative_to(data_dir).as_posix() for p in data_dir.rglob("*"))
    assert created_files == ["memory", "memory/dialog.md", "memory/projects.md", "memory/rules.md"]


# 测试 FTS5 检索插件的 SQL 级过期过滤（today 边界）、归档屏蔽以及文件修改后的增量同步
def test_fts5_retriever_temporal_expiry_archive_and_incremental_sync(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    factory = PluginManager.from_entries(["plugins"], repo_root).retrievers["fts5_bm25"]
    retriever = factory({})

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    (mem_dir / "archive").mkdir(parents=True)
    sched = mem_dir / "schedule.md"
    sched.write_text(
        "# 日程\n"
        "- [2026-11-15] 参加 Atlas 2.0 冬季压测演练。 (until: 2026-11-20)\n"
        "- [2026-10-01] 参加旧版迁移评审会。 (until: 2026-10-15)\n",
        encoding="utf-8",
    )
    (mem_dir / "archive" / "2026-10.md").write_text(
        "# 归档\n- [2026-10-01] 已归档的神秘火星计划。\n",
        encoding="utf-8",
    )

    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)

    # 截止当日（until == today）应命中
    on_day = memory.search_hits("冬季压测演练", today=date(2026, 11, 20))
    assert on_day and "冬季压测演练" in on_day[0].snippet

    # 截止次日（until < today）应被 SQL 直接过滤，无需重建索引
    next_day = memory.search_hits("冬季压测演练", today=date(2026, 11, 21))
    assert next_day == []

    # 归档目录默认不参与检索
    assert memory.search_hits("神秘火星计划", today=date(2026, 11, 20)) == []

    # 动态改写磁盘文件后，增量同步应立刻反映最新内容并移除旧内容
    sched.write_text(
        "# 日程\n"
        "- [2026-11-21] 启动星链遥测新里程碑。\n",
        encoding="utf-8",
    )
    # 触发明显 mtime/size 变化后立刻可搜新词且旧词消失
    updated_hits = memory.search_hits("星链遥测新里程碑", today=date(2026, 11, 21))
    assert updated_hits and "星链遥测新里程碑" in updated_hits[0].snippet
    assert memory.search_hits("旧版迁移评审会", today=date(2026, 10, 10)) == []

    # 高频主题词出现在 >=10 条目中绝大多数行（SQLite FTS5 BM25 IDF 钳位到 ~1e-6）时仍须命中且正分排序
    atlas_file = memory.memory_dir / "projects.md"
    atlas_file.write_text(
        "# 项目\n" + "".join(f"- [2026-11-22] Atlas 子任务 {i} 使用 Go 服务。\n" for i in range(12)),
        encoding="utf-8",
    )
    atlas_hits = memory.search_hits("Atlas", today=date(2026, 11, 22))
    assert atlas_hits and atlas_hits[0].score > 0.0 and "Atlas" in atlas_hits[0].snippet


# 测试 FTS5Retriever 去线程锁且 async_search_hits 按 ADR 0003 红线 #3 通过 asyncio.to_thread 卸载重索引不冻住事件循环
async def test_fts5_retriever_lockless_and_async_offload_nonblocking(tmp_path: Path) -> None:
    from plugins.fts5_retriever import FTS5Retriever

    retriever = FTS5Retriever()
    assert not hasattr(retriever, "_lock")

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)
    for idx in range(12):
        (mem_dir / f"topic_{idx:02d}.md").write_text(
            f"# 主题 {idx}\n- [2026-12-07] 异步检索条目 AsyncToken{idx:02d} 验证不阻塞事件循环。\n",
            encoding="utf-8",
        )
    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)
    try:
        # 并发启动多个 async_search_hits 与事件循环心跳任务，验证零竞态且主循环保持活跃
        beats = [0]

        # 独立心跳协程：确认重索引卸载到工作线程期间事件循环不被阻塞
        async def _heartbeat() -> None:
            for _ in range(3):
                beats[0] += 1
                await asyncio.sleep(0)

        results = await asyncio.gather(
            memory.async_search_hits("AsyncToken00", limit=3),
            memory.async_search_hits("AsyncToken05", limit=3),
            memory.async_search_hits("AsyncToken11", limit=3),
            _heartbeat(),
        )
        assert beats[0] == 3
        assert results[0] and "AsyncToken00" in results[0][0].snippet
        assert results[1] and "AsyncToken05" in results[1][0].snippet
        assert results[2] and "AsyncToken11" in results[2][0].snippet
    finally:
        retriever.close()


# 回归测试：async_search_hits 在重索引途中遭连续 CancelledError 或紧接 close() 时绝不双线程并发写 SQLite、不丢文档且不报库已关闭
async def test_fts5_retriever_cancel_mid_sync_and_deferred_close_no_corruption(tmp_path: Path) -> None:
    import time
    from plugins.fts5_retriever import FTS5Retriever, _RootFTSIndex

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)
    doc_count = 40
    for idx in range(doc_count):
        (mem_dir / f"doc_{idx:02d}.md").write_text(
            f"# 笔记 {idx:02d}\n- [2026-12-07] 取消压测关键词 CancelSyncTok{idx:02d}。\n",
            encoding="utf-8",
        )

    orig_index_file = _RootFTSIndex._index_file
    active_workers = [0]
    max_overlap = [0]
    worker_errors: list[BaseException] = []

    # 包裹 _index_file 注入微小耗时并统计并发执行线程数，精确捕获取消后的双线程重叠竞态
    def _instrumented_index_file(
        self: _RootFTSIndex,
        display_path: str,
        text: str,
        *,
        track_expiry: bool,
        is_archive: int,
    ):
        active_workers[0] += 1
        max_overlap[0] = max(max_overlap[0], active_workers[0])
        try:
            time.sleep(0.002)
            return orig_index_file(
                self,
                display_path,
                text,
                track_expiry=track_expiry,
                is_archive=is_archive,
            )
        except BaseException as exc:
            worker_errors.append(exc)
            raise
        finally:
            active_workers[0] -= 1

    retriever = FTS5Retriever()
    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)
    _RootFTSIndex._index_file = _instrumented_index_file  # type: ignore[method-assign]
    try:
        # 1. 连续拉起并中途取消 5 个 async_search_hits，随后立即执行干净检索
        for idx in range(5):
            task = asyncio.create_task(memory.async_search_hits(f"CancelSyncTok{idx:02d}", limit=3))
            await asyncio.sleep(0.004)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        # 所有 40 篇文档必须 100% 可检出，且全程最多 1 个工作线程接触共享内存连接
        for idx in range(doc_count):
            hits = await memory.async_search_hits(f"CancelSyncTok{idx:02d}", limit=3)
            assert hits and f"CancelSyncTok{idx:02d}" in hits[0].snippet, f"文档 {idx:02d} 静默丢失"
        assert max_overlap[0] == 1, f"检测到 {max_overlap[0]} 个工作线程并发写入同一 SQLite 连接"
        assert worker_errors == [], f"工作线程出现异常：{worker_errors!r}"

        # 2. 取消在途重建后立即调用 close()，工作线程不得因连接被提前关闭而抛 ProgrammingError
        (mem_dir / "doc_extra.md").write_text(
            "# 新增\n- [2026-12-07] 关闭延迟测试 CloseDeferredTok。\n",
            encoding="utf-8",
        )
        retriever2 = FTS5Retriever()
        memory2 = MemoryStore(data_dir, create_dirs=False, retriever=retriever2)
        t_close = asyncio.create_task(memory2.async_search_hits("CloseDeferredTok", limit=3))
        await asyncio.sleep(0.006)
        t_close.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_close
        retriever2.close()
        # 等待在途工作线程自然收尾并触发延迟关闭回调
        inflight = getattr(retriever2, "_inflight", None)
        if inflight is not None and not inflight.done():
            await asyncio.shield(inflight)
        await asyncio.sleep(0)
        assert retriever2._indices == {}  # noqa: SLF001
        assert worker_errors == [], f"close() 提前关库导致工作线程崩溃：{worker_errors!r}"
    finally:
        _RootFTSIndex._index_file = orig_index_file  # type: ignore[method-assign]
        retriever.close()

    # 3. sync() 事务中途抛错回滚时，fingerprints 与 file_lines 必须同步回滚，不出现静默缺失
    idx_obj = _RootFTSIndex()
    try:
        all_searchable, _ = memory.iter_searchable_files("data/memory")
        searchable = all_searchable[:6]
        seen = [0]

        # 在第 3 篇文档处强制抛错，验证事务回滚后元数据缓存与 SQLite 保持一致
        def _fail_third(
            self: _RootFTSIndex,
            display_path: str,
            text: str,
            *,
            track_expiry: bool,
            is_archive: int,
        ):
            seen[0] += 1
            if seen[0] == 3:
                raise RuntimeError("injected sync boom")
            return orig_index_file(
                self,
                display_path,
                text,
                track_expiry=track_expiry,
                is_archive=is_archive,
            )

        _RootFTSIndex._index_file = _fail_third  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="injected sync boom"):
                idx_obj.sync(searchable, is_archive_root=False)
        finally:
            _RootFTSIndex._index_file = orig_index_file  # type: ignore[method-assign]

        assert idx_obj.fingerprints == {}
        assert idx_obj.file_lines == {}
        assert idx_obj.conn.execute("SELECT COUNT(*) FROM chunks_meta").fetchone()[0] == 0
    finally:
        idx_obj.close()


# 测试 AssistantApp 与 eval CLI 支持按配置或 --retriever 参数无缝切换 fts5_bm25 与 linear
def test_app_and_eval_cli_integrate_fts5_plugin(tmp_path: Path) -> None:
    from evals import main as eval_main
    from personal_assistant.assistant.app import AssistantApp

    repo_root = Path(__file__).resolve().parent.parent

    # 校验 AssistantApp 默认启用配置中的 fts5_bm25 检索器
    async def _check_app() -> None:
        app = await AssistantApp.create(
            data_root=tmp_path / "app_data",
            config_path=repo_root / "config" / "tools.json",
            project_root=repo_root,
            llm=NoopModelClient(),
        )
        try:
            status = await app.status()
            assert status["retriever"] == "fts5_bm25"
        finally:
            await app.aclose()

    asyncio.run(_check_app())

    out_linear = tmp_path / "linear.json"
    out_fts5 = tmp_path / "fts5.json"
    assert eval_main(["--mode", "search", "--retriever", "linear", "--output", str(out_linear)]) == 0
    assert eval_main(["--mode", "search", "--retriever", "fts5_bm25", "--output", str(out_fts5)]) == 0
    rep_linear = json.loads(out_linear.read_text(encoding="utf-8"))
    rep_fts5 = json.loads(out_fts5.read_text(encoding="utf-8"))
    assert rep_linear["retriever"] == "linear"
    assert rep_fts5["retriever"] == "fts5_bm25"
