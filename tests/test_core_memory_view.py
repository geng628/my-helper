"""核心记忆只读视图、零动态日期、遗忘协同与仅清 _session_prompts 精准刷新测试。"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from personal_assistant.agent.tools import ToolRegistry
from personal_assistant.ai import AssistantMessage, ModelProfile, ModelsConfig
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.builtin_tools import MemoryToolsetProvider
from personal_assistant.assistant.consolidator import ConsolidationPolicy
from personal_assistant.assistant.context import ContextAssembler
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.assistant.prompts import format_system_prompt
from personal_assistant.assistant.watch_store import WatchEvent
from personal_assistant.shared.forgetting import REDACTED
from personal_assistant.shared.primitives import SHANGHAI_TZ
from tests._fakes import ScriptedModelClient


# 验证稳定高价值主题优先不被 events.md/facts.md 按字母序挤出，且严格遵守字符与单主题条数上限
def test_core_memory_view_priority_order_and_truncation_budgets(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "data")
    day = date(2026, 11, 20)

    # 故意先写按字母序靠前的 events.md（大量文本）与裸备忘 facts.md
    memory.apply_memory_operations(
        "events",
        "近期事件",
        "一般活动记录",
        [{"op": "add", "text": f"活动记录第 {i} 项：" + "甲" * 80} for i in range(1, 6)],
        today=day,
    )
    memory.remember_user_statement("这是裸备忘原话，不应进入核心记忆视图", message_id=101)
    memory.apply_memory_operations(
        "preferences",
        "个人偏好",
        "长期偏好",
        [{"op": "add", "text": "沟通偏好极简中文、先结论后细节"}],
        today=day,
    )
    memory.apply_memory_operations(
        "profile",
        "个人画像",
        "基础画像",
        [{"op": "add", "text": "常驻上海，主要使用 Rust 和 Python"}],
        today=day,
    )
    memory.apply_memory_operations(
        "persona",
        "互动风格",
        "人设偏好",
        [{"op": "add", "text": "希望助手像严谨的结对工程师"}],
        today=day,
    )
    memory.apply_memory_operations(
        "user",
        "用户背景",
        "长期背景",
        [{"op": "add", "text": "习惯夜间深度学习与写代码"}],
        today=day,
    )

    # 1. 紧张字符预算下，核心高价值主题全部按优先级保底，绝不被字母序靠前的 events.md 挤出，且排除 facts.md
    tight_view = memory.read_core_memory_view(today=day, max_chars=420, max_items_per_topic=8)
    assert len(tight_view) <= 420
    assert "常驻上海，主要使用 Rust 和 Python" in tight_view
    assert "沟通偏好极简中文、先结论后细节" in tight_view
    assert "希望助手像严谨的结对工程师" in tight_view
    assert "习惯夜间深度学习与写代码" in tight_view
    assert "这是裸备忘原话" not in tight_view
    assert tight_view.index("data/memory/profile.md") < tight_view.index("data/memory/preferences.md")
    assert tight_view.index("data/memory/preferences.md") < tight_view.index("data/memory/persona.md")
    assert tight_view.index("data/memory/persona.md") < tight_view.index("data/memory/user.md")
    assert "search_markdown" in tight_view and "read_markdown" in tight_view

    # 2. 单主题条数上限生效并附带检索提示
    memory.apply_memory_operations(
        "projects",
        "项目列表",
        "工程项目",
        [{"op": "add", "text": f"稳定工程目标 {i}"} for i in range(1, 12)],
        today=day,
    )
    per_topic_view = memory.read_core_memory_view(today=day, max_chars=4000, max_items_per_topic=3)
    project_section = per_topic_view.split("### data/memory/projects.md\n", 1)[1].split("\n\n", 1)[0]
    project_bullets = [ln for ln in project_section.splitlines() if ln.startswith("- ")]
    assert len(project_bullets) == 3
    assert "稳定工程目标 1" in project_section
    assert "稳定工程目标 4" not in project_section
    assert "search_markdown" in per_topic_view and "read_markdown" in per_topic_view


# 验证元数据全剥离、零动态日期红线、注入 today 过期过滤以及排除索引/归档/规则/隐藏/暂存行
def test_core_memory_view_metadata_stripping_expiry_and_exclusions(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "data")
    today_d1 = date(2026, 11, 20)
    today_d2 = date(2026, 11, 25)

    # 准备各类需要排除的文件与目录
    memory.save_rule("默认使用简体中文", source="user")
    memory.archive_dir.mkdir(parents=True, exist_ok=True)
    (memory.archive_dir / "2026-10.md").write_text("# 归档\n- [2026-10-01] [v1] 归档旧内容\n", encoding="utf-8")
    (memory.memory_dir / ".hidden.md").write_text("# 隐藏\n- [2026-11-20] [v1] 隐藏敏感项\n", encoding="utf-8")

    # 写入结构化主题文件，混合各类元数据标签、暂存行、历史尾部 until 与带 until 的临时日程（未过期与已过期均不进核心视图）
    (memory.memory_dir / "preferences.md").write_text(
        "\n".join(
            [
                "# 个人偏好",
                "- [2026-11-20] [v2] (supersedes: v1) (src: raw#1-3) 代码评审偏好直指根因",
                "- [2026-11-20 09:30] (msg#42) 喜欢手冲浅烘咖啡",
                "- [2026-11-20] [v1] (until: 2026-11-22) 2026-11-22 临时出差行程",
                "- [2026-11-20] 历史格式临时安排 (until: 2026-11-20)",
                "- [2026-11-20] [v1] (until: 2026-11-19) 已过期临时习惯",
                "- [2026-11-20 10:00] (turn#abc123) 尚未提交的暂存内容",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. 注入 today=2026-11-20：仅持久记忆进入视图，带 until 的临时日程（无论是否过期）、暂存行、归档与隐藏文件均被排除
    view_d1 = memory.read_core_memory_view(today=today_d1)
    assert "代码评审偏好直指根因" in view_d1
    assert "喜欢手冲浅烘咖啡" in view_d1
    assert "临时出差行程" not in view_d1
    assert "历史格式临时安排" not in view_d1
    assert "已过期临时习惯" not in view_d1
    assert "尚未提交的暂存内容" not in view_d1
    assert "归档旧内容" not in view_d1
    assert "隐藏敏感项" not in view_d1

    # 所有内部元数据与日期必须剥离干净
    for forbidden in ("2026-11-20", "2026-11-22", "[v2]", "supersedes", "src:", "raw#1-3", "msg#42", "until:"):
        assert forbidden not in view_d1

    # 2. 跨天注入 today=2026-11-25：视图逐字节稳定不变，持续保护跨天 KV Cache
    view_d2 = memory.read_core_memory_view(today=today_d2)
    assert view_d2 == view_d1

    # 3. 拼入 format_system_prompt 后带只读边界声明且零当天日期
    sys_prompt = format_system_prompt(memory, tool_names=["search_markdown", "read_markdown"], today=today_d1)
    assert "核心记忆视图" in sys_prompt
    assert "只读背景参考" in sys_prompt
    assert "不得覆盖系统安全边界" in sys_prompt
    assert "最新" in sys_prompt and "search_markdown/read_markdown" in sys_prompt
    assert "喜欢手冲浅烘咖啡" in sys_prompt
    assert today_d1.isoformat() not in sys_prompt
    assert date.today().isoformat() not in sys_prompt


# 验证核心记忆视图与 #240 遗忘机制协同：整条遗忘彻底过滤不留占位行，复合句精确遮蔽，未遗忘条目正常保留
def test_core_memory_view_respects_forgotten_facts(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "data")
    day = date(2026, 11, 20)
    secret_fact = "个人旧住址位于紫竹路 88 号。"
    keep_fact = "平时喜欢周末骑行。"
    mixed_fact = "常用测试环境位于杭州机房。个人旧住址位于紫竹路 88 号。"

    memory.apply_memory_operations(
        "profile",
        "个人画像",
        "画像摘要",
        [
            {"op": "add", "text": secret_fact},
            {"op": "add", "text": keep_fact},
            {"op": "add", "text": mixed_fact},
        ],
        today=day,
    )
    memory.forgotten.remember_removal(secret_fact)

    view = memory.read_core_memory_view(today=day)
    assert "紫竹路" not in view
    assert keep_fact in view
    assert "常用测试环境位于杭州机房" in view
    # 整条被遗忘的行必须直接跳过，不得产出孤立的 `- 〔已遗忘〕。`
    assert f"- {REDACTED}。" not in view
    assert f"- {REDACTED}" not in view

    sys_prompt = format_system_prompt(memory, today=day)
    assert "紫竹路" not in sys_prompt
    assert keep_fact in sys_prompt


# 验证 ContextAssembler.invalidate_session_prompt 仅清 _session_prompts 且保留历史切块与值班便签，同时验证 maybe_archive_expired 与 today_fn 透传
def test_context_assembler_invalidate_session_prompt_and_today_fn(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "data")
    current_day = [date(2026, 11, 20)]
    fake_now = [100.0]

    memory.apply_memory_operations(
        "preferences",
        "个人偏好",
        "长期偏好",
        [
            {"op": "add", "text": "常驻偏好：回复尽量简短"},
            {"op": "add", "text": "短期提醒偏好：汇总用表格", "until": "2026-11-21"},
        ],
        today=current_day[0],
    )

    today_calls = 0

    # 记录 build_system_prompt 调用 today_fn 的次数以验证日期透传
    def tracked_today() -> date:
        nonlocal today_calls
        today_calls += 1
        return current_day[0]

    assembler = ContextAssembler(
        memory,
        prompt_cache_ttl_seconds=300.0,
        clock=lambda: fake_now[0],
        today_fn=tracked_today,
    )
    registry = ToolRegistry()

    # 1. 持久偏好进入系统提示，带 until 的临时日程被排除且不含行首日期；记录 today_fn 被 build_system_prompt 调用
    p_day1 = assembler.get_session_system_prompt("chat-a", registry)
    p_day1_b = assembler.get_session_system_prompt("chat-b", registry)
    assert today_calls == 2
    assert "常驻偏好：回复尽量简短" in p_day1
    assert "短期提醒偏好：汇总用表格" not in p_day1
    assert "2026-11-20" not in p_day1

    # 预置两张活跃会话表：历史切块游标与值班便签回放映射
    assembler._history_trim_floors["chat-a"] = 12
    assembler._history_trim_floors["chat-b"] = 34
    assembler.record_turn_watch_notes("chat-a", 15, raw_summary="便签A", injected_pointer="便签A")
    assembler.record_turn_watch_notes("chat-b", 35, raw_summary="便签B", injected_pointer="便签B")

    # 2. 写入新持久偏好后，单会话 invalidate_session_prompt("chat-a") 仅清 chat-a 的 _session_prompts
    memory.apply_memory_operations(
        "preferences",
        "个人偏好",
        "长期偏好",
        [{"op": "add", "text": "新增偏好：关键改动附回退验证"}],
        today=date(2026, 11, 23),
    )
    current_day[0] = date(2026, 11, 23)
    assembler.invalidate_session_prompt("chat-a")
    assert "chat-a" not in assembler._session_prompts
    assert "chat-b" in assembler._session_prompts
    assert assembler._history_trim_floors == {"chat-a": 12, "chat-b": 34}
    assert set(assembler._turn_watch_notes.keys()) == {"chat-a", "chat-b"}

    # 重新获取 chat-a 立即看到新偏好，而 chat-b 仍保持旧缓存冻结
    p_a_refreshed = assembler.get_session_system_prompt("chat-a", registry)
    assert "新增偏好：关键改动附回退验证" in p_a_refreshed
    assert "新增偏好：关键改动附回退验证" not in assembler.get_session_system_prompt("chat-b", registry)
    assert p_day1_b == assembler.get_session_system_prompt("chat-b", registry)

    # 3. 全量 invalidate_session_prompt() 仅清全部 _session_prompts，保留其余两张表
    assembler.invalidate_session_prompt()
    assert assembler._session_prompts == {}
    assert assembler._history_trim_floors == {"chat-a": 12, "chat-b": 34}
    assert set(assembler._turn_watch_notes.keys()) == {"chat-a", "chat-b"}

    # 4. maybe_archive_expired() 归档过期项时同样仅清 _session_prompts，不伤另外两张表
    assembler.get_session_system_prompt("chat-a", registry)
    archived = assembler.maybe_archive_expired(date(2026, 11, 23))
    assert archived.get("data/memory/preferences.md") == 1
    assert assembler._session_prompts == {}
    assert assembler._history_trim_floors == {"chat-a": 12, "chat-b": 34}
    assert set(assembler._turn_watch_notes.keys()) == {"chat-a", "chat-b"}

    # 5. reset_session("chat-a") 仍三张表一起清（保持 /refresh 与 /new 语义）
    assembler.get_session_system_prompt("chat-a", registry)
    assembler.reset_session("chat-a")
    assert "chat-a" not in assembler._session_prompts
    assert "chat-a" not in assembler._history_trim_floors
    assert "chat-a" not in assembler._turn_watch_notes
    assert assembler._history_trim_floors == {"chat-b": 34}


# 验证 save_rule（新增/替换/删除成功触发、失败不触发）、reload_llm 精准刷新以及热聊后台沉淀不破冻结缓存
async def test_save_rule_reload_llm_targeted_refresh_and_hot_consolidation_freeze(tmp_path: Path) -> None:
    fake_now = [1000.0]
    current_day = date(2026, 11, 20)
    cons_payload = json.dumps(
        {
            "memories": [
                {
                    "topic": "preferences",
                    "title": "个人偏好",
                    "index_summary": "长期技术偏好",
                    "operations": [{"op": "add", "text": "首选极简类型注解与纯函数"}],
                }
            ]
        },
        ensure_ascii=False,
    )
    cons_llm = ScriptedModelClient([AssistantMessage.from_text(cons_payload, stop_reason="stop")])
    chat_llm = ScriptedModelClient([AssistantMessage.from_text(f"回复{i}", stop_reason="stop") for i in range(6)])
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=chat_llm,
        consolidator_llm=cons_llm,
        consolidation_policy=ConsolidationPolicy(max_unconsolidated_messages=4, keep_recent_messages=2, min_batch_messages=2),
        today_fn=lambda: current_day,
        clock=lambda: fake_now[0],
        prompt_cache_ttl_seconds=300.0,
        auto_consolidate=True,
        auto_compact=False,
    )
    try:
        # 建立热聊会话并预置历史切块边界
        await app.chat("第一轮热聊", chat_id="s1")
        sys_t1 = chat_llm.contexts[0].system_prompt
        app.context_assembler._history_trim_floors["s1"] = 77

        # 1. 热聊期后台沉淀写入新偏好，绝不清 _session_prompts，次轮保持逐字节冻结
        fake_now[0] += 30.0
        r2 = await app.chat("第二轮触发沉淀", chat_id="s1")
        assert r2["consolidation_scheduled"] is True
        await app.wait_for_consolidation(timeout=5.0)
        assert "s1" in app.context_assembler._session_prompts
        fake_now[0] += 30.0
        await app.chat("第三轮仍在冻结窗口", chat_id="s1")
        assert chat_llm.contexts[2].system_prompt == sys_t1
        assert "首选极简类型注解与纯函数" not in chat_llm.contexts[2].system_prompt
        app.context_assembler.record_turn_watch_notes("s1", 88, raw_summary="便签1", injected_pointer="便签1")

        # 2. save_rule 失败路径（空参数）绝不误清 _session_prompts
        bad_res = await app.tools.execute("save_rule", json.dumps({"statement": "", "replace_file": ""}))
        assert bad_res.is_error is True
        assert "s1" in app.context_assembler._session_prompts

        # 3. save_rule 新增成功 -> 精准清除 _session_prompts，但保留 _history_trim_floors 与 _turn_watch_notes
        add_res = await app.tools.execute("save_rule", json.dumps({"statement": "称呼我为阿舟"}))
        assert add_res.is_error is False
        assert app.context_assembler._session_prompts == {}
        assert app.context_assembler._history_trim_floors["s1"] == 77
        assert 88 in app.context_assembler._turn_watch_notes["s1"]
        refreshed_after_add = app.get_session_system_prompt("s1", app.tools)
        assert "称呼我为阿舟" in refreshed_after_add
        # 同时已沉淀的新偏好也随本次重建进入核心记忆视图且不含当天日期
        assert "首选极简类型注解与纯函数" in refreshed_after_add
        assert current_day.isoformat() not in refreshed_after_add

        # 4. save_rule 替换与删除均精准清除 _session_prompts 且保留历史切块与便签
        rule_file = sorted(app.memory.rules_dir.glob("*.md"))[0].name
        upd_res = await app.tools.execute(
            "save_rule",
            json.dumps({"statement": "称呼我为小舟", "replace_file": rule_file}),
        )
        assert upd_res.is_error is False
        assert app.context_assembler._session_prompts == {}
        assert app.context_assembler._history_trim_floors["s1"] == 77
        refreshed_after_upd = app.get_session_system_prompt("s1", app.tools)
        assert "称呼我为小舟" in refreshed_after_upd
        assert "称呼我为阿舟" not in refreshed_after_upd

        updated_rule_file = sorted(app.memory.rules_dir.glob("*.md"))[0].name
        del_res = await app.tools.execute(
            "save_rule",
            json.dumps({"statement": "", "replace_file": updated_rule_file}),
        )
        assert del_res.is_error is False
        assert app.context_assembler._session_prompts == {}
        assert app.context_assembler._history_trim_floors["s1"] == 77
        assert "称呼我为小舟" not in app.get_session_system_prompt("s1", app.tools)

        # 5. reload_llm 切换模型仅清 _session_prompts，严格保留 _history_trim_floors 与 _turn_watch_notes
        models_cfg = ModelsConfig(
            default="m2",
            models={
                "m1": ModelProfile(name="m1", api="openai-completions", model="demo-1", base_url="http://127.0.0.1:9999/v1", api_key="k1"),
                "m2": ModelProfile(name="m2", api="openai-completions", model="demo-2", base_url="http://127.0.0.1:9999/v1", api_key="k2"),
            },
        )
        app.get_session_system_prompt("s1", app.tools)
        assert "s1" in app.context_assembler._session_prompts
        app.reload_llm(model_name="m2", models_cfg=models_cfg)
        assert app.context_assembler._session_prompts == {}
        assert app.context_assembler._history_trim_floors["s1"] == 77
        assert 88 in app.context_assembler._turn_watch_notes["s1"]
        assert "demo-2" in app.get_session_system_prompt("s1", app.tools)

        # 6. reset_session_prompt 供 /refresh 与 /new 使用的既有语义不变（全清三张表）
        await app.reset_session_prompt("s1")
        assert "s1" not in app.context_assembler._session_prompts
        assert "s1" not in app.context_assembler._history_trim_floors
        assert "s1" not in app.context_assembler._turn_watch_notes
    finally:
        await app.aclose()


# 验证 MemoryToolsetProvider 的 on_rules_changed 回调在异常时故障开放，不影响规则落盘
async def test_memory_toolset_provider_on_rules_changed_fail_open(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "data")
    calls = 0

    # 模拟异常回调以验证故障开放语义
    def broken_callback() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("callback boom")

    registry = ToolRegistry()
    registry.register_provider(MemoryToolsetProvider(memory, on_rules_changed=broken_callback))
    res = await registry.execute("save_rule", json.dumps({"statement": "遇到异常回调时规则仍须落盘"}))
    assert res.is_error is False
    assert calls == 1
    assert "遇到异常回调时规则仍须落盘" in memory.read_rules_summary()


# 验证值班员只读上下文复用核心记忆视图并按当前逻辑日期过滤过期项
async def test_watchman_context_reuses_core_memory_view(tmp_path: Path) -> None:
    app = await AssistantApp.create(
        data_root=tmp_path / "data",
        llm=ScriptedModelClient(["ok"]),
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        ref_now = datetime(2026, 11, 25, 9, 0, tzinfo=SHANGHAI_TZ)
        app.memory.apply_memory_operations(
            "preferences",
            "个人偏好",
            "偏好摘要",
            [
                {"op": "add", "text": "高度关注 Rust 异步生态发布"},
                {"op": "add", "text": "已结束的短期展会关注", "until": "2026-11-20"},
            ],
            today=date(2026, 11, 18),
        )
        engine = app.create_watchman_engine(target_chat_id="w1", deliver=lambda _cid, _txt: None)
        ev = WatchEvent(
            seq=1,
            id="evt-000001",
            source="rss:rust",
            at=ref_now.isoformat(),
            title="Rust 1.90 发布",
            text="新版本带来多项异步改进",
            url="https://example.com/rust",
        )
        ctx = await engine._build_watchman_context([ev], target_chat_id="w1", ref_now=ref_now)
        assert "高度关注 Rust 异步生态发布" in ctx.system_prompt
        assert "已结束的短期展会关注" not in ctx.system_prompt
    finally:
        await app.aclose()
