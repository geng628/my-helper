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
        assert idx_obj.doc_entries == {}
        assert idx_obj.term_to_perm_docs == {}
        assert idx_obj.term_to_timed_docs == {}
        assert idx_obj.conn.execute("SELECT COUNT(*) FROM chunks_meta").fetchone()[0] == 0
    finally:
        idx_obj.close()


# 测试文档级+行级两层融合：实体/时间/主题分布在文档不同行时应稳压仅单行高分撞词的干扰文档
def test_fts5_hierarchical_doc_line_fusion_ranks_cross_line_above_single_line_decoy(tmp_path: Path) -> None:
    from plugins.fts5_retriever import FTS5Retriever

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)

    # 正主文档（中性文件名与标题）：实体 Mercury/2026 与主题“容灾”分散在相隔 10 行的不同正文行，整篇覆盖 3/3 查询词
    padding = "\n".join(f"- 常规例会记录第 {i} 项：核对日常监控指标与告警阈值。" for i in range(1, 11))
    (mem_dir / "alpha_record.md").write_text(
        "# 年度项目纪要\n"
        "- [2026-08] Mercury 核心团队启动年度稳定性治理项目。\n"
        f"{padding}\n"
        "- 最终结论：落地异地容灾切换方案应对突发流量。\n",
        encoding="utf-8",
    )
    # 干扰文档（相近篇幅）：文件名与正文同句撞上“容灾”+2026（单行局部得分严格高于正主任意单行），但整篇缺稀有实体 Mercury
    (mem_dir / "beta_容灾.md").write_text(
        "# 通用运维手册\n"
        "- 2026 演练模板：常规异地容灾检查清单与值班流程。\n"
        f"{padding}\n",
        encoding="utf-8",
    )
    # 填充背景文档（filler_0 提及一次 Mercury 使 Mercury 与“容灾”DF 相同，保证纯单行下 beta 更高、两层融合下 alpha 胜出）
    for idx in range(5):
        extra_note = "Mercury 周边模块例行巡检。" if idx == 0 else "检查数据库连接池与日志轮转。"
        (mem_dir / f"filler_{idx}.md").write_text(
            f"# 背景文档 {idx}\n"
            f"- 常规记录 {idx}：{extra_note}\n"
            f"- 常规记录 {idx} 补充：同步依赖版本与静态检查。\n",
            encoding="utf-8",
        )

    retriever = FTS5Retriever()
    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)
    try:
        hits = memory.search_hits("Mercury 2026 容灾", limit=5, today=date(2026, 11, 20))
        assert hits
        assert hits[0].path == "data/memory/alpha_record.md"
        # 单文件内合并两个非相邻互补窗口，同时包含实体/年份与主题结论
        assert "Mercury" in hits[0].snippet
        assert "容灾" in hits[0].snippet
        assert "\n  ...\n" in hits[0].snippet
    finally:
        retriever.close()


# 测试过期行绝对禁止参与文档级加分、绝不让全过期文档借标题复活、且绝不泄露进合并后的多窗口摘要
def test_fts5_expired_lines_never_boost_doc_score_or_leak_into_merged_snippet(tmp_path: Path) -> None:
    from plugins.fts5_retriever import FTS5Retriever

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)

    # 1. 含已过期行的混合文档：实体 Orion 永久存在，但主题 quantumrouter 与机密词位于已过期行
    (mem_dir / "mixed_timeline.md").write_text(
        "# 团队记录\n"
        "- [2026-10-01] Orion 网关首批灰度指标已归档。\n"
        "- [2026-10-02] 普通上下文说明行一。\n"
        "- [2026-10-03] 过期机密条目 SECRET_LEAK_GUARD quantumrouter (until: 2026-10-15)\n"
        "- [2026-10-04] 普通上下文说明行二。\n"
        "- [2026-10-05] Orion 网关二期压测报告已完成。\n"
        "- [2026-10-06] 常规收尾备忘。\n",
        encoding="utf-8",
    )
    # 2. 对照文档（不含过期行，永久有效词频略高于 mixed_timeline）：若过期行泄露进文档级加分则会被反超
    (mem_dir / "peer_active_only.md").write_text(
        "# 团队记录\n"
        "- [2026-10-01] Orion 网关首批灰度指标已归档。\n"
        "- [2026-10-02] Orion 网关常规巡检状态正常。\n"
        "- [2026-10-05] Orion 网关二期压测报告已完成。\n"
        "- [2026-10-06] 常规收尾备忘。\n",
        encoding="utf-8",
    )
    # 3. 干净有效文档：永久行同时覆盖实体 Orion 与主题 quantumrouter
    (mem_dir / "clean_active.md").write_text(
        "# 架构方案\n"
        "- [2026-11-01] Orion 核心链路正式启用 quantumrouter 动态路由。\n",
        encoding="utf-8",
    )
    # 4. 全过期文档：标题含关键词，但唯一正文行已过期，过期后绝不可借标题或文档级索引复活
    (mem_dir / "all_expired_only.md").write_text(
        "# 星舰发射演练计划\n"
        "- [2026-10-01] 星舰发射演练计划现场彩排 (until: 2026-10-15)\n",
        encoding="utf-8",
    )
    # 5. 跨行限时文档：有效期内可跨行融合，过期后对应限时词立即从文档级与行级退出
    (mem_dir / "timed_crossline.md").write_text(
        "# Cobalt 迁移备忘\n"
        "- [2026-11-01] Cobalt 集群准备跨机房迁移。\n"
        "- [2026-11-02] 填充行 A。\n"
        "- [2026-11-03] 填充行 B。\n"
        "- [2026-11-04] 填充行 C。\n"
        "- [2026-11-05] 填充行 D。\n"
        "- [2026-11-06] 临时切换端口 7443 仅用于演练 (until: 2026-11-25)\n",
        encoding="utf-8",
    )

    retriever = FTS5Retriever()
    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)
    try:
        ref_day = date(2026, 11, 20)
        # (a) 已过期词单独搜索必须 0 命中
        assert memory.search_hits("SECRET_LEAK_GUARD", limit=5, today=ref_day) == []

        # (b) 混合文档里的已过期词 quantumrouter 绝不得参与文档级加分：
        #     clean_active 首位，且有效词频更高的 peer_active_only 必须严格高于 mixed_timeline
        hits_q = memory.search_hits("Orion quantumrouter", limit=5, today=ref_day)
        assert hits_q and hits_q[0].path == "data/memory/clean_active.md"
        score_by_path = {h.path: h.score for h in hits_q}
        assert "data/memory/peer_active_only.md" in score_by_path
        assert "data/memory/mixed_timeline.md" in score_by_path
        assert score_by_path["data/memory/peer_active_only.md"] > score_by_path["data/memory/mixed_timeline.md"]
        assert all("SECRET_LEAK_GUARD" not in h.snippet for h in hits_q)

        # (c) 命中 mixed_timeline.md 两侧有效行并合并窗口时，夹在中间的已过期行绝不能泄露进 snippet
        hits_orion = memory.search_hits("Orion 网关灰度压测", limit=5, today=ref_day)
        mixed_hits = [h for h in hits_orion if h.path == "data/memory/mixed_timeline.md"]
        assert len(mixed_hits) == 1
        assert "首批灰度" in mixed_hits[0].snippet
        assert "二期压测" in mixed_hits[0].snippet
        assert "SECRET_LEAK_GUARD" not in mixed_hits[0].snippet
        assert "quantumrouter" not in mixed_hits[0].snippet

        # (d) 全过期文档：截止当日可命中，次日必须完全消失（标题不得让其复活）
        assert memory.search_hits("星舰发射演练计划", limit=5, today=date(2026, 10, 15))
        assert memory.search_hits("星舰发射演练计划", limit=5, today=date(2026, 10, 16)) == []

        # (e) 跨行限时文档：有效期内跨行融合命中，过期后 7443 立刻失效且绝不泄露
        active_timed = memory.search_hits("Cobalt 7443", limit=5, today=date(2026, 11, 20))
        assert active_timed and active_timed[0].path == "data/memory/timed_crossline.md"
        assert "7443" in active_timed[0].snippet
        assert memory.search_hits("7443", limit=5, today=date(2026, 11, 26)) == []
        expired_timed = memory.search_hits("Cobalt 7443", limit=5, today=date(2026, 11, 26))
        assert all("7443" not in h.snippet for h in expired_timed)
    finally:
        retriever.close()


# 回归测试：过期行绝不污染微型语料活跃 chunk 计数门控、限时有效行与等价永久行同分、空目录彻底清理孤儿且超大文件走 MATCH 精准命中
def test_fts5_active_chunk_gate_timed_parity_empty_dir_cleanup_and_large_file_match(tmp_path: Path) -> None:
    from plugins.fts5_retriever import FTS5Config, FTS5Retriever

    # 1. Must-Fix 1：2 条有效行 + 20 条已过期行，活跃 chunk 数 <10，应与物理删除过期行完全等值
    d_gate = tmp_path / "gate"
    (d_gate / "memory").mkdir(parents=True)
    expired_bulk = "\n".join(f"- 过期噪音条目 {i} (until: 2026-06-01)" for i in range(20))
    (d_gate / "memory" / "tiny.md").write_text(
        f"# 微型笔记\n- alpha 有效事实一\n- alpha 有效事实二\n{expired_bulk}\n",
        encoding="utf-8",
    )
    d_gate_clean = tmp_path / "gate_clean"
    (d_gate_clean / "memory").mkdir(parents=True)
    (d_gate_clean / "memory" / "tiny.md").write_text(
        "# 微型笔记\n- alpha 有效事实一\n- alpha 有效事实二\n",
        encoding="utf-8",
    )
    strict_cfg = FTS5Config(min_term_coverage=0.22, min_bm25_score=10.0)
    r_gate, r_clean = FTS5Retriever(strict_cfg), FTS5Retriever(strict_cfg)
    try:
        h_exp = MemoryStore(d_gate, create_dirs=False, retriever=r_gate).search_hits(
            "alpha oov1 oov2", limit=5, today=date(2026, 6, 2)
        )
        h_clean = MemoryStore(d_gate_clean, create_dirs=False, retriever=r_clean).search_hits(
            "alpha oov1 oov2", limit=5, today=date(2026, 6, 2)
        )
        assert len(h_exp) == 1 and len(h_clean) == 1
        assert h_exp[0].score == h_clean[0].score
    finally:
        r_gate.close()
        r_clean.close()

    # 2. Must-Fix 2a：目录内文件全删空后再次检索，必须彻底清理 SQLite 与内存文档级倒排孤儿
    d_empty = tmp_path / "empty_cleanup"
    (d_empty / "memory").mkdir(parents=True)
    f_only = d_empty / "memory" / "only.md"
    f_only.write_text("# 唯一笔记\n- perm_token 永久行\n- timed_token 限时行 (until: 2026-12-31)\n", encoding="utf-8")
    r_empty = FTS5Retriever()
    m_empty = MemoryStore(d_empty, create_dirs=False, retriever=r_empty)
    try:
        assert m_empty.search_hits("perm_token", limit=5, today=date(2026, 6, 2))
        f_only.unlink()
        assert m_empty.search_hits("perm_token", limit=5, today=date(2026, 6, 2)) == []
        idx_obj = next(iter(r_empty._indices.values()))  # noqa: SLF001
        assert idx_obj.fingerprints == {}
        assert idx_obj.file_lines == {}
        assert idx_obj.doc_entries == {}
        assert idx_obj.term_to_perm_docs == {}
        assert idx_obj.term_to_timed_docs == {}
        assert idx_obj.conn.execute("SELECT COUNT(*) FROM chunks_meta").fetchone()[0] == 0
    finally:
        r_empty.close()

    # 3. Must-Fix 2b：未过期限时行正文词与文件名重合时，不得与永久元数据补位叠加致 tf 翻倍
    d_timed, d_perm = tmp_path / "timed_parity", tmp_path / "perm_parity"
    (d_timed / "memory").mkdir(parents=True)
    (d_perm / "memory").mkdir(parents=True)
    (d_timed / "memory" / "hyperdrive_plan.md").write_text(
        "# Plan\n- routine note\n- hyperdrive launch (until: 2026-12-31)\n", encoding="utf-8"
    )
    (d_perm / "memory" / "hyperdrive_plan.md").write_text(
        "# Plan\n- routine note\n- hyperdrive launch\n", encoding="utf-8"
    )
    r_timed, r_perm = FTS5Retriever(), FTS5Retriever()
    try:
        ht = MemoryStore(d_timed, create_dirs=False, retriever=r_timed).search_hits(
            "hyperdrive launch", limit=5, today=date(2026, 6, 2)
        )
        hp = MemoryStore(d_perm, create_dirs=False, retriever=r_perm).search_hits(
            "hyperdrive launch", limit=5, today=date(2026, 6, 2)
        )
        assert ht and hp and ht[0].score == hp[0].score
    finally:
        r_timed.close()
        r_perm.close()

    # 4. Must-Fix 4：超 2000 行大文件自动走 FTS5 MATCH + LIMIT 分流路径并精准命中稀有词
    d_big = tmp_path / "big_file"
    (d_big / "memory").mkdir(parents=True)
    big_lines = ["# Large Log"] + [f"- Line {i}: routine heartbeat ok." for i in range(1, 2400)]
    big_lines[1800] = "- Line 1800: rareneedle deployed on cluster omega."
    (d_big / "memory" / "huge.md").write_text("\n".join(big_lines) + "\n", encoding="utf-8")
    r_big = FTS5Retriever()
    try:
        hb = MemoryStore(d_big, create_dirs=False, retriever=r_big).search_hits(
            "rareneedle omega", limit=5, today=date(2026, 6, 2)
        )
        assert hb and hb[0].path == "data/memory/huge.md" and hb[0].line == 1801
        assert "rareneedle" in hb[0].snippet
    finally:
        r_big.close()


# 测试单文件严格仅占 1 个 Top-K 槽位，以及单文件内多高分窗口的互补选取、重叠区间合并与省略号分隔
def test_fts5_single_slot_per_file_and_merged_multi_snippet_windows(tmp_path: Path) -> None:
    from plugins.fts5_retriever import FTS5Config, FTS5Retriever

    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)

    # 长文档：第 3 行命中首段关键句，中间隔 15 行无关日志，第 20 行命中第二段互补关键句
    filler = "\n".join(f"- 过程日志第 {i} 行：记录常规心跳状态。" for i in range(1, 16))
    (mem_dir / "long_doc.md").write_text(
        "# 架构演进笔记\n"
        "- 背景说明。\n"
        "- 第一阶段：Apollo 调度器引入增量快照机制。\n"
        "- 补充说明一。\n"
        f"{filler}\n"
        "- 第二阶段：Apollo 最终切换至零停机蓝绿发布。\n"
        "- 收尾记录。\n",
        encoding="utf-8",
    )
    # 紧邻重叠窗口测试文档：第 3 行与第 6 行窗口 [1..5] 和 [4..8] 重叠，合并后应无缝连续无 ...
    (mem_dir / "adjacent_doc.md").write_text(
        "# 重叠窗口验证\n"
        "- 序言行。\n"
        "- Helios 模块启用压缩索引。\n"
        "- 中间过渡行一。\n"
        "- 中间过渡行二。\n"
        "- Helios 模块补充限流保护。\n"
        "- 结尾行。\n",
        encoding="utf-8",
    )
    # 另两篇同主题文档：验证 long_doc 绝不重复占坑挤出 Top-3
    (mem_dir / "peer_a.md").write_text(
        "# 协同文档 A\n"
        "- Apollo 调度器在灰度环境完成增量快照验证。\n",
        encoding="utf-8",
    )
    (mem_dir / "peer_b.md").write_text(
        "# 协同文档 B\n"
        "- Apollo 蓝绿发布脚本已归档至运维仓库。\n",
        encoding="utf-8",
    )

    retriever_2 = FTS5Retriever(FTS5Config(max_hits_per_file=2))
    retriever_1 = FTS5Retriever(FTS5Config(max_hits_per_file=1))
    mem_2 = MemoryStore(data_dir, create_dirs=False, retriever=retriever_2)
    mem_1 = MemoryStore(data_dir, create_dirs=False, retriever=retriever_1)
    try:
        # 1. limit=3 时三篇相关文档各占 1 槽，绝不出现同文件重复占坑
        hits = mem_2.search_hits("Apollo 增量快照 蓝绿发布", limit=3, today=date(2026, 11, 20))
        paths = [h.path for h in hits]
        assert len(paths) == 3
        assert len(set(paths)) == 3
        assert set(paths) == {
            "data/memory/long_doc.md",
            "data/memory/peer_a.md",
            "data/memory/peer_b.md",
        }

        # 2. long_doc 单条结果合并两个非相邻高分窗口并以 "  ..." 分隔
        long_hit = next(h for h in hits if h.path == "data/memory/long_doc.md")
        assert "增量快照" in long_hit.snippet
        assert "蓝绿发布" in long_hit.snippet
        assert "\n  ...\n" in long_hit.snippet

        # 3. max_hits_per_file=1 时仅输出单个主窗口，不含省略号分隔符
        hits_single_win = mem_1.search_hits("Apollo 增量快照 蓝绿发布", limit=3, today=date(2026, 11, 20))
        long_single = next(h for h in hits_single_win if h.path == "data/memory/long_doc.md")
        assert "\n  ...\n" not in long_single.snippet

        # 4. 重叠窗口合并后应为单一连续区间，无省略号且行号严格递增不重复
        adj_hits = mem_2.search_hits("Helios 压缩索引 限流保护", limit=3, today=date(2026, 11, 20))
        assert adj_hits and adj_hits[0].path == "data/memory/adjacent_doc.md"
        assert "压缩索引" in adj_hits[0].snippet
        assert "限流保护" in adj_hits[0].snippet
        assert "\n  ...\n" not in adj_hits[0].snippet
        line_nums = [int(line.strip().split(":", 1)[0]) for line in adj_hits[0].snippet.splitlines()]
        assert line_nums == sorted(set(line_nums))
    finally:
        retriever_2.close()
        retriever_1.close()


# 测试通用英语词干归一化一致性、技术标识符/短词保护与跨行负例零误召回
def test_english_stemming_consistency_identifier_protection_and_zero_false_positives(tmp_path: Path) -> None:
    from personal_assistant.shared.text_search import tokenize_text
    from plugins.fts5_retriever import FTS5Retriever

    # 1. 同族词形归一化一致（哑音 e、-ed/-ing、双元音/短双辅音保护、-ts/-rs 复数与基础不规则动词）
    equivalent_groups = [
        ("practice", "practices", "practiced", "practicing"),
        ("create", "creates", "created", "creating"),
        ("configure", "configures", "configured", "configuring"),
        ("cache", "caches", "cached", "caching"),
        ("merge", "merges", "merged", "merging"),
        ("live", "lives", "lived", "living"),
        ("move", "moves", "moved", "moving"),
        ("use", "uses", "used", "using"),
        ("make", "makes", "made", "making"),
        ("write", "writes", "wrote", "written", "writing"),
        ("choose", "chooses", "chose", "chosen", "choosing"),
        ("leave", "leaves", "left", "leaving"),
        ("injure", "injures", "injured", "injuring"),
        ("see", "saw", "seen", "seeing"),
        ("agree", "agreed", "agreeing"),
        ("free", "freed", "freeing"),
        ("add", "added", "adding"),
        ("err", "erred", "erring"),
        ("embed", "embedded", "embedding"),
        ("project", "projects"),
        ("user", "users"),
        ("server", "servers"),
        ("teach", "taught"),
        ("grow", "grew", "grown"),
        ("break", "broke", "broken"),
    ]
    for group in equivalent_groups:
        stems = [tokenize_text(word, for_query=True) for word in group]
        assert all(len(s) == 1 for s in stems), f"词形组 {group} 分词长度异常：{stems}"
        assert len({s[0] for s in stems}) == 1, f"词形组 {group} 未归一化到同一词干：{stems}"

    # 2. 保护代码标识符、协议名、短缩写、-eed 原形词与常见技术名词，绝不误伤或撞进停用词
    for protected in (
        "macos", "js", "ts", "rs", "nodejs", "redis", "atlas", "status", "https",
        "string", "spring", "speed", "need", "feed", "seed", "proceed",
        "exception", "subscription", "function", "led", "sat",
    ):
        assert tokenize_text(protected, for_query=False) == [protected]
    assert tokenize_text("https", for_query=True) != tokenize_text("http", for_query=True)
    assert tokenize_text("note noted noting", for_query=True) == ["note", "note", "note"]
    assert tokenize_text("theme themes", for_query=True) == ["theme", "theme"]
    assert tokenize_text("hope hoped", for_query=True) != tokenize_text("hop hopped", for_query=True)
    assert tokenize_text("care cared", for_query=True) != tokenize_text("car cars", for_query=True)
    assert tokenize_text("plan planned", for_query=True) != tokenize_text("plane planes", for_query=True)

    # 3. 端到端检索验证词形匹配召回 + 跨行高相似负例零误召回 + 删除文件后倒排干净移除
    data_dir = tmp_path / "data"
    mem_dir = data_dir / "memory"
    mem_dir.mkdir(parents=True)
    morph_doc = mem_dir / "journal.md"
    morph_doc.write_text(
        "# Weekly Engineering Journal\n"
        "- Yesterday users practiced incident drills after servers were configured.\n"
        "- One runner embedded custom trail maps while creating new alerts.\n"
        "- Atlas gateway listens on port 9092 with SQLite WAL mode.\n",
        encoding="utf-8",
    )
    for idx in range(5):
        (mem_dir / f"bg_{idx}.md").write_text(
            f"# Background {idx}\n"
            f"- Routine check {idx}: verify backup snapshots and disk quota.\n"
            f"- Routine note {idx}: keep logs clean and readable.\n",
            encoding="utf-8",
        )

    retriever = FTS5Retriever()
    memory = MemoryStore(data_dir, create_dirs=False, retriever=retriever)
    try:
        h1 = memory.search_hits("user practice server configure", limit=3)
        assert h1 and h1[0].path == "data/memory/journal.md"
        h2 = memory.search_hits("embed create trail alert", limit=3)
        assert h2 and h2[0].path == "data/memory/journal.md"

        # 跨行负例：仅 1 个常见词 Atlas 命中，其余全 OOV 词，必须 0 误召回
        assert memory.search_hits("Atlas Redis sentinel quorum password failover", limit=5) == []
        # 纯 OOV 负例必须 0 误召回
        assert memory.search_hits("quantum superconducting cryogenic qubit calibration", limit=5) == []

        # 删除文件后增量同步应彻底清理文档级倒排表，避免幽灵召回
        morph_doc.unlink()
        assert memory.search_hits("embed create trail alert", limit=3) == []
    finally:
        retriever.close()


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
