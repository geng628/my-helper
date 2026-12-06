"""工作区图片安全加载、魔数校验、上下文按需注入、视觉能力降级与多通道端到端多模态测试（TDD）。"""
from __future__ import annotations

import base64
import io
import json
import os
import stat
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from urllib.error import HTTPError

import pytest

from personal_assistant.agent.plugins import PluginManager
from personal_assistant.agent.tools import ToolRegistry
from personal_assistant.ai import (
    ApiProviderRegistry,
    AssistantMessage,
    AssistantMessageEvent,
    Context,
    ImageBlock,
    ModelClient,
    ModelProfile,
    ModelsConfig,
    OpenAICompletionsProvider,
    StreamDone,
    StreamOptions,
    TextDelta,
    TokenUsage,
    UserMessage,
)
from personal_assistant.assistant.app import AssistantApp
from personal_assistant.assistant.attachments import (
    MAX_VISION_IMAGE_BYTES,
    MAX_VISION_IMAGES_PER_TURN,
    TurnImageCollector,
    build_inbound_attachments_prompt,
    extract_inbound_image_paths,
    load_workspace_image,
    load_workspace_images,
    save_uploaded_bytes,
    sniff_image_magic,
)
from personal_assistant.assistant.context import (
    ContextAssembler,
    TurnContextProjector,
    append_alternating_message,
    context_has_images,
    strip_context_images,
)
from personal_assistant.assistant.memory import MemoryStore
from personal_assistant.shared.primitives import REPO_ROOT

_PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR-vision-png-bytes-1234"
_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF-vision-jpg-bytes-5678"
_WEBP_BYTES = b"RIFF\x24\x00\x00\x00WEBP-vision-webp-bytes-9012"
_GIF_BYTES = b"GIF89a\x01\x00\x01\x00-vision-gif-bytes-3456"


# 测试严格文件头魔数嗅探与单张工作区图片加载：覆盖 4 种真图、假扩展名/SVG/截断头、超限、空文件及软链/穿越/硬链拦截
def test_sniff_image_magic_and_workspace_image_security_boundaries(tmp_path: Path) -> None:
    assert sniff_image_magic(_PNG_BYTES) == "image/png"
    assert sniff_image_magic(_JPEG_BYTES) == "image/jpeg"
    assert sniff_image_magic(_WEBP_BYTES) == "image/webp"
    assert sniff_image_magic(_GIF_BYTES) == "image/gif"
    assert sniff_image_magic(b"plain text pretending to be png") is None
    assert sniff_image_magic(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>") is None
    assert sniff_image_magic(b"RIFF\x00\x00\x00\x00AVI ") is None
    assert sniff_image_magic(b"RIFF") is None
    assert sniff_image_magic(b"") is None

    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    cfg_dir = data_root / "config"
    ws.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)
    secret_file = cfg_dir / "models.dsl"
    # 即使受保护凭据以 PNG 魔数开头，也必须被 Inode/路径隔离拦截
    secret_file.write_bytes(_PNG_BYTES + b"secret")

    # 1. 真 PNG 即使使用 .bin 扩展名也能凭魔数安全加载
    meta_bin = save_uploaded_bytes(
        ws, _PNG_BYTES, filename="opaque.bin", media_type="application/octet-stream", today=date(2026, 12, 6)
    )
    loaded = load_workspace_image(ws, meta_bin.rel_path, data_root=data_root, require_uploads_prefix=True)
    assert loaded.media_type == "image/png"
    assert base64.b64decode(loaded.data_b64) == _PNG_BYTES

    # 2. 伪装为 .png 的纯文本文件、SVG 与空文件均必须被严格拒绝
    fake_png = save_uploaded_bytes(
        ws, b"hello not a png", filename="fake.png", media_type="image/png", today=date(2026, 12, 6)
    )
    with pytest.raises(ValueError, match="魔数"):
        load_workspace_image(ws, fake_png.rel_path, data_root=data_root, require_uploads_prefix=True)

    svg_file = ws / "uploads" / "2026-12-06" / "icon.svg"
    svg_file.write_bytes(b"<svg></svg>")
    with pytest.raises(ValueError, match="魔数"):
        load_workspace_image(ws, "uploads/2026-12-06/icon.svg", data_root=data_root)

    empty_png = ws / "uploads" / "2026-12-06" / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(ValueError, match="为空"):
        load_workspace_image(ws, "uploads/2026-12-06/empty.png", data_root=data_root)

    # 3. 超过多模态大小上限（测试用 128 字节上限与默认 5 MiB 常量）必须被拒绝
    assert MAX_VISION_IMAGE_BYTES == 5 * 1024 * 1024
    big_png = ws / "uploads" / "2026-12-06" / "big.png"
    big_png.write_bytes(_PNG_BYTES + (b"x" * 200))
    with pytest.raises(ValueError, match="超过上限"):
        load_workspace_image(ws, "uploads/2026-12-06/big.png", max_bytes=128, data_root=data_root)

    # 4. 符号链接、路径穿越、受保护目录硬链接、FIFO 与 uploads 前缀越界全部拒绝
    outside_png = tmp_path / "outside.png"
    outside_png.write_bytes(_PNG_BYTES)
    sym_png = ws / "uploads" / "2026-12-06" / "sym.png"
    os.symlink(outside_png, sym_png)
    with pytest.raises(ValueError, match="符号链接"):
        load_workspace_image(ws, "uploads/2026-12-06/sym.png", data_root=data_root)

    with pytest.raises(ValueError, match=r"\.\."):
        load_workspace_image(ws, "../outside.png", data_root=data_root)

    hardlink_secret = ws / "uploads" / "2026-12-06" / "hl_secret.png"
    os.link(secret_file, hardlink_secret)
    with pytest.raises(ValueError, match="硬链接"):
        load_workspace_image(ws, "uploads/2026-12-06/hl_secret.png", data_root=data_root)

    fifo_png = ws / "uploads" / "2026-12-06" / "pipe.png"
    os.mkfifo(fifo_png)
    assert stat.S_ISFIFO(os.lstat(fifo_png).st_mode)
    with pytest.raises(ValueError, match="普通文件"):
        load_workspace_image(ws, "uploads/2026-12-06/pipe.png", data_root=data_root)

    chart_png = ws / "chart.png"
    chart_png.write_bytes(_PNG_BYTES)
    with pytest.raises(ValueError, match="uploads/"):
        load_workspace_image(ws, "chart.png", data_root=data_root, require_uploads_prefix=True)
    # require_uploads_prefix=False 时允许读取工作区普通图片
    assert load_workspace_image(ws, "chart.png", data_root=data_root, require_uploads_prefix=False).media_type == "image/png"


# 测试批量图片加载上限/去重/优雅降级与标准附件头路径提取（不误扫非图片附件与普通正文）
def test_load_workspace_images_limits_graceful_fallback_and_header_extraction(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    ws = data_root / "workspace"
    ws.mkdir(parents=True)

    metas = [
        save_uploaded_bytes(ws, _PNG_BYTES + bytes([i]), filename=f"img{i}.png", today=date(2026, 12, 6))
        for i in range(5)
    ]
    txt_meta = save_uploaded_bytes(ws, b"plain note", filename="note.txt", today=date(2026, 12, 6))
    fake_meta = save_uploaded_bytes(
        ws, b"not-real-png", filename="bad.png", media_type="image/png", today=date(2026, 12, 6)
    )

    # 仅提取标准提示头中的 `- 图片：` 行，绝不误提 `- 文件：` 或正文伪造行
    prompt = build_inbound_attachments_prompt(
        [metas[0], txt_meta, fake_meta],
        "正文里提及 - 图片：`data/workspace/uploads/2026-12-06/injected.png`（不应提取）",
    )
    extracted = extract_inbound_image_paths(prompt)
    assert extracted == (f"data/workspace/{metas[0].rel_path}", f"data/workspace/{fake_meta.rel_path}")
    assert extract_inbound_image_paths("普通用户提问，不含附件头") == ()

    # 去重 + 单轮上限 4 张 + 单张伪造/缺失优雅降级不崩
    assert MAX_VISION_IMAGES_PER_TURN == 4
    batch = load_workspace_images(
        ws,
        [
            f"data/workspace/{metas[0].rel_path}",
            metas[0].rel_path,  # 重复路径应去重
            metas[1].rel_path,
            fake_meta.rel_path,
            "uploads/2026-12-06/deleted.png",
            metas[2].rel_path,
        ],
        max_images=4,
        data_root=data_root,
        require_uploads_prefix=True,
    )
    assert len(batch.images) == 2
    assert any("超出上限" in note for note in batch.notices)
    assert any("图片不可读取/已移除" in note and fake_meta.rel_path in note for note in batch.notices)
    assert any("图片不可读取/已移除" in note and "deleted.png" in note for note in batch.notices)

    # TurnImageCollector 单轮收集上限与原子 drain
    collector = TurnImageCollector(max_images=2)
    img_a = ImageBlock.from_bytes(_PNG_BYTES, "image/png", filename="a.png")
    img_b = ImageBlock.from_bytes(_JPEG_BYTES, "image/jpeg", filename="b.jpg")
    assert collector.add("a.png", img_a) == 1
    assert collector.add("b.jpg", img_b) == 2
    with pytest.raises(ValueError, match="最多加载 2 张"):
        collector.add("c.png", img_a)
    drained = collector.drain_pending()
    assert len(drained) == 2
    assert collector.drain_pending() == ()


# 测试 ContextAssembler 按需注入、SQLite 零存 Base64、近期历史窗口淘汰、已删图降级与投影器字数免疫
def test_context_assembler_on_demand_images_recent_window_and_storage_invariant(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    mem = MemoryStore(data_root)
    ws = mem.workspace_dir
    assembler = ContextAssembler(mem)
    reg = ToolRegistry()

    m1 = save_uploaded_bytes(ws, _PNG_BYTES, filename="old.png", today=date(2026, 12, 6))
    m2 = save_uploaded_bytes(ws, _JPEG_BYTES, filename="recent.jpg", today=date(2026, 12, 6))
    m3 = save_uploaded_bytes(ws, _WEBP_BYTES, filename="current.webp", today=date(2026, 12, 6))

    p1 = build_inbound_attachments_prompt([m1], "第一张旧图")
    p2 = build_inbound_attachments_prompt([m2], "第二张近期图")
    p3 = build_inbound_attachments_prompt([m3], "当前最新图")

    history: list[dict[str, object]] = [
        {"id": 1, "role": "user", "content": p1, "created_at": "2026-12-06T09:00:00+08:00"},
        {"id": 2, "role": "assistant", "content": "旧图已看", "created_at": "2026-12-06T09:01:00+08:00"},
        {"id": 3, "role": "user", "content": p2, "created_at": "2026-12-06T09:05:00+08:00"},
        {"id": 4, "role": "assistant", "content": "近期图已看", "created_at": "2026-12-06T09:06:00+08:00"},
    ]

    # 1. max_image_history_turns=1：当轮与最近 1 轮历史载图，更早历史保持轻量化纯文本占位
    ctx = assembler.assemble(
        system_prompt="sys",
        summary_text="早期摘要",
        history=history,
        user_text=p3,
        registry=reg,
        today=date(2026, 12, 6),
        max_image_history_turns=1,
    )
    user_msgs = [m for m in ctx.messages if isinstance(m, UserMessage)]
    # 第 0 条合并了前情摘要与第 1 条旧历史（不应加载 m1）
    assert user_msgs[0].images == ()
    # 第 1 条是近期历史 p2（加载 m2 JPEG）
    assert len(user_msgs[1].images) == 1
    assert user_msgs[1].images[0].media_type == "image/jpeg"
    # 第 2 条是当轮 p3（加载 m3 WEBP）
    assert len(user_msgs[2].images) == 1
    assert user_msgs[2].images[0].media_type == "image/webp"

    # 2. append_alternating_message 合并连续 UserMessage（例如仅有前情摘要无历史时）绝不丢图
    merged_list = [UserMessage(content="<system-reminder>摘要</system-reminder>")]
    append_alternating_message(
        merged_list,
        UserMessage(content="看图", images=(ImageBlock.from_bytes(_PNG_BYTES, "image/png"),)),
    )
    assert len(merged_list) == 1
    assert isinstance(merged_list[0], UserMessage) and len(merged_list[0].images) == 1

    # 3. 近期历史图片事后被删除时，优雅降级为文本说明而不崩
    (ws / m2.rel_path).unlink()
    ctx_deleted = assembler.assemble(
        system_prompt="sys",
        summary_text="",
        history=history,
        user_text="追问刚才那张图",
        registry=reg,
        today=date(2026, 12, 6),
        max_image_history_turns=1,
    )
    hist_recent = [m for m in ctx_deleted.messages if isinstance(m, UserMessage)][1]
    assert hist_recent.images == ()
    assert "图片不可读取/已移除" in hist_recent.content

    # 4. vision_enabled=False 时跳过像素加载并注入清晰中文提示
    ctx_novision = assembler.assemble(
        system_prompt="sys",
        summary_text="",
        history=[],
        user_text=p3,
        registry=reg,
        today=date(2026, 12, 6),
        vision_enabled=False,
    )
    assert context_has_images(ctx_novision) is False
    assert isinstance(ctx_novision.messages[0], UserMessage)
    assert "当前模型不支持多模态图片直传" in ctx_novision.messages[0].content

    # 5. strip_context_images 纯函数剥离全部图片并追加降级提示
    stripped = strip_context_images(ctx, notice="[已降级纯文本]")
    assert context_has_images(ctx) is True
    assert context_has_images(stripped) is False
    assert isinstance(stripped.messages[-1], UserMessage)
    assert "[已降级纯文本]" in stripped.messages[-1].content

    # 6. TurnContextProjector 绝不把大图片 Base64 计入折叠字符阈值
    big_img = ImageBlock.from_bytes(_PNG_BYTES + (b"\x55" * 10000), "image/png")
    projector = TurnContextProjector(trigger_chars=500, keep_tail_messages=0, min_result_chars=100)
    big_ctx = Context(messages=(UserMessage(content="短文本", images=(big_img,)),))
    assert projector(big_ctx) is big_ctx


# 测试 models_dsl 视觉能力预设默认值、自定义覆盖、显式 vision 声明与非法报错，以及 App 预判与 HTTP 400 自动降级
def test_models_dsl_vision_capability_and_app_http400_fallback(tmp_path: Path) -> None:
    compiler = PluginManager.from_entries(["plugins"], REPO_ROOT).compilers["models_dsl"]
    compiled = compiler.compile(
        "use deepseek sk-ds\n"
        "add claude sk-ant\n"
        "add gemini sk-gem\n"
        "add openai sk-oai\n"
        "add qwen qwen-vl-max sk-qwen\n"
        "model custom_v {\n"
        "  base_url https://api.example.com/v1\n"
        "  model my-vl\n"
        "  api_key sk-c\n"
        "  vision true\n"
        "}\n",
        "models.dsl",
    )
    cfg = ModelsConfig.from_dict(compiled)
    assert cfg.get_profile("deepseek").vision is False
    assert cfg.get_profile("anthropic").vision is True
    assert cfg.get_profile("gemini").vision is True
    assert cfg.get_profile("openai").vision is True
    # 覆盖默认模型名时不误套预设默认 vision=False，留空由运行期按需协商
    assert cfg.get_profile("qwen").vision is None
    assert cfg.get_profile("custom_v").vision is True

    with pytest.raises(ValueError, match="vision 取值非法"):
        compiler.compile(
            "model bad {\n  base_url https://x.com/v1\n  model m\n  vision maybe\n}\n",
            "bad.dsl",
        )

    # 1. 声明 vision=False 的模型（如 deepseek-chat）：绝不发送 image_url 数组，且 SQLite 零存 Base64
    seen_deepseek_payloads: list[dict[str, object]] = []

    # 模拟 DeepSeek 仅接收纯文本字符串的流式端点
    def _deepseek_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del url, headers, abort_signal
        seen_deepseek_payloads.append(payload)
        yield 'data: {"choices": [{"delta": {"content": "收到文本路径"}, "finish_reason": "stop"}]}\n'
        yield "data: [DONE]\n"

    reg_ds = ApiProviderRegistry()
    reg_ds.register(OpenAICompletionsProvider(post_stream=_deepseek_stream))
    ds_client = ModelClient(
        profile=ModelProfile(
            name="deepseek",
            api="openai-completions",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key="sk-ds",
            vision=False,
        ),
        registry=reg_ds,
    )
    app_ds = AssistantApp(
        data_root=tmp_path / "data_ds",
        llm=ds_client,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        meta = save_uploaded_bytes(app_ds.memory.workspace_dir, _PNG_BYTES, filename="pic.png", today=date(2026, 12, 6))
        prompt = build_inbound_attachments_prompt([meta], "看下这张图")
        res = app_ds.chat(prompt, chat_id="ds-chat")
        assert res["reply"] == "收到文本路径"
        last_wire = seen_deepseek_payloads[0]["messages"][-1]  # type: ignore[index]
        assert isinstance(last_wire["content"], str)
        assert "当前模型不支持多模态图片直传" in last_wire["content"]
        # 验证 SQLite 绝不存原始 Base64
        persisted = app_ds.state.active_messages("ds-chat")
        b64_png = base64.b64encode(_PNG_BYTES).decode("ascii")
        assert all(b64_png not in str(row["content"]) for row in persisted)
    finally:
        app_ds.close()

    # 2. vision=None 的未知自定义模型：首次带图遭 HTTP 400 拒绝多模态时自动降级纯文本重试一次并成功
    seen_custom_payloads: list[dict[str, object]] = []

    # 首次收到 image_url 数组返回模拟 DeepSeek 风格 HTTP 400，二次纯文本重试返回成功
    def _flaky_text_only_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del headers, abort_signal
        seen_custom_payloads.append(payload)
        msgs = payload["messages"]
        assert isinstance(msgs, list)
        if isinstance(msgs[-1]["content"], list):
            raise HTTPError(
                url,
                400,
                "Bad Request",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error": {"message": "unknown variant `image_url`, expected `text`"}}'),
            )
        yield 'data: {"choices": [{"delta": {"content": "降级纯文本回复成功"}, "finish_reason": "stop"}]}\n'
        yield "data: [DONE]\n"

    reg_custom = ApiProviderRegistry()
    reg_custom.register(OpenAICompletionsProvider(post_stream=_flaky_text_only_stream))
    custom_client = ModelClient(
        profile=ModelProfile(
            name="custom-text",
            api="openai-completions",
            base_url="https://api.example.com/v1",
            model="custom-text-only",
            api_key="sk-custom",
            vision=None,
        ),
        registry=reg_custom,
    )
    app_custom = AssistantApp(
        data_root=tmp_path / "data_custom",
        llm=custom_client,
        max_turn_steps=1,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        meta2 = save_uploaded_bytes(
            app_custom.memory.workspace_dir, _JPEG_BYTES, filename="shot.jpg", today=date(2026, 12, 6)
        )
        res2 = app_custom.chat(build_inbound_attachments_prompt([meta2], "帮我解读"), chat_id="c-chat")
        assert res2["reply"] == "降级纯文本回复成功"
        assert len(seen_custom_payloads) == 2
        assert isinstance(seen_custom_payloads[0]["messages"][-1]["content"], list)  # type: ignore[index]
        assert isinstance(seen_custom_payloads[1]["messages"][-1]["content"], str)  # type: ignore[index]
        assert "已自动降级为纯文本路径模式" in seen_custom_payloads[1]["messages"][-1]["content"]  # type: ignore[index]
    finally:
        app_custom.close()

    # 3. 无关的 HTTP 400（如 context_length_exceeded）绝不可被误判为视觉降级而静默吞掉
    def _context_limit_400_stream(
        url: str,
        payload: dict[str, object],
        headers: dict[str, str],
        *,
        abort_signal: object = None,
    ) -> Iterator[str]:
        del payload, headers, abort_signal
        raise HTTPError(
            url,
            400,
            "Bad Request",
            {},  # type: ignore[arg-type]
            io.BytesIO(b'{"error": {"message": "maximum context_length exceeded for image input"}}'),
        )

    reg_err = ApiProviderRegistry()
    reg_err.register(OpenAICompletionsProvider(post_stream=_context_limit_400_stream))
    err_client = ModelClient(
        profile=ModelProfile(
            name="custom-err",
            api="openai-completions",
            base_url="https://api.example.com/v1",
            model="custom-v",
            api_key="sk-err",
            vision=None,
        ),
        registry=reg_err,
    )
    app_err = AssistantApp(
        data_root=tmp_path / "data_err",
        llm=err_client,
        auto_consolidate=False,
        auto_compact=False,
    )
    try:
        meta3 = save_uploaded_bytes(
            app_err.memory.workspace_dir, _PNG_BYTES, filename="a.png", today=date(2026, 12, 6)
        )
        with pytest.raises(RuntimeError, match="context_length"):
            app_err.chat(build_inbound_attachments_prompt([meta3], "看图"), chat_id="err-chat")
    finally:
        app_err.close()
