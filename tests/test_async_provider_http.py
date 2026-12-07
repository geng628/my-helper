"""Layer 1 异步大模型 HTTP 传输底座（personal_assistant/ai/providers/http.py）与四大翻译器真实回环流式单元测试。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import ssl
import time
from collections.abc import AsyncIterator

import httpx
import pytest

from personal_assistant.ai import (
    AnthropicMessagesProvider,
    ApiProviderRegistry,
    AsyncProviderHttpClient,
    CacheMonitor,
    Context,
    GoogleGenAIProvider,
    ModelClient,
    ModelProfile,
    OpenAICompletionsProvider,
    OpenAIReasoningProvider,
    ProviderHttpStatusError,
    StreamDone,
    StreamError,
    TextDelta,
    ThinkingDelta,
    UserMessage,
    aiter_sse_events,
)
from personal_assistant.ai.providers import http as http_mod


# 构造按块异步吐出字节序列的测试响应流
class _AsyncChunks(httpx.AsyncByteStream):
    # 保存预设字节块
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.closed = False

    # 逐块异步吐出字节
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    # 标记响应流已关闭
    async def aclose(self) -> None:
        self.closed = True


# 验证显式 5 跳安全重定向循环：剥离全部 6 类敏感鉴权头、拦死已鉴权降级、遵循 307/308 POST 与 301/302/303 GET 语义
async def test_provider_http_explicit_redirect_loop_header_stripping_and_downgrade_guard() -> None:
    seen: list[tuple[str, str, dict[str, str], bytes]] = []

    # 模拟重定向与协议守卫路由的 MockTransport
    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        seen.append((request.method, str(request.url), {k.lower(): v for k, v in request.headers.items()}, body))
        if request.url.host == "src.example" and request.url.path == "/same307":
            return httpx.Response(307, headers={"Location": "/same-dest"})
        if request.url.host == "src.example" and request.url.path == "/same-dest":
            return httpx.Response(200, json={"method": request.method, "body": json.loads(body.decode("utf-8"))})
        if request.url.host == "src.example" and request.url.path == "/cross307":
            return httpx.Response(307, headers={"Location": "https://dst.example/target"})
        if request.url.host == "src.example" and request.url.path == "/cross302":
            return httpx.Response(302, headers={"Location": "https://dst.example/get-target"})
        if request.url.host == "dst.example" and request.url.path == "/target":
            return httpx.Response(200, json={"method": request.method, "body": json.loads(body.decode("utf-8"))})
        if request.url.host == "dst.example" and request.url.path == "/get-target":
            return httpx.Response(200, json={"method": request.method, "body_len": len(body)})
        if request.url.host == "src.example" and request.url.path == "/downgrade":
            return httpx.Response(302, headers={"Location": "http://src.example/plain"})
        if request.url.host == "src.example" and request.url.path == "/plain":
            return httpx.Response(200, json={"ok": "plain"})
        if request.url.host == "src.example" and request.url.path == "/bad-scheme":
            return httpx.Response(302, headers={"Location": "file:///etc/passwd"})
        if request.url.host == "src.example" and request.url.path == "/no-loc":
            return httpx.Response(302)
        if request.url.host == "loop.example":
            n = int(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(302, headers={"Location": f"https://loop.example/{n + 1}"})
        return httpx.Response(500, text="unexpected")

    sensitive_hdrs = {
        "Authorization": "Bearer tok-alpha",
        "X-Api-Key": "ant-key-1",
        "X-Goog-Api-Key": "goog-key-1",
        "X-Subscription-Token": "sub-tok-1",
        "Cookie": "session=abc",
        "Proxy-Authorization": "Basic eDp5",
        "X-Custom": "keep",
    }

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_handler)) as client:
        # 1) 同源 307 保留 POST 载荷与全部鉴权头
        r_same = await client.post_json("https://src.example/same307", {"k": 1}, sensitive_hdrs, max_retries=0)
        assert r_same == {"method": "POST", "body": {"k": 1}}
        assert seen[-1][2]["authorization"] == "Bearer tok-alpha"

        # 2) 跨源 307 保留 POST 载荷，但必须剥离全部 6 类敏感头与调用方显式 Host 头
        seen.clear()
        r_cross = await client.post_json(
            "https://src.example/cross307",
            {"k": 2},
            {**sensitive_hdrs, "Host": "src.example"},
            max_retries=0,
        )
        assert r_cross == {"method": "POST", "body": {"k": 2}}
        for hdr_name in ("authorization", "x-api-key", "x-goog-api-key", "x-subscription-token", "cookie", "proxy-authorization"):
            assert hdr_name not in seen[-1][2]
        assert seen[-1][2]["host"] == "dst.example"
        assert seen[-1][2]["x-custom"] == "keep"

        # 3) 跨源 302 将 POST 切换为 GET 并清空请求体与 content-type
        seen.clear()
        r_get = await client.post_json("https://src.example/cross302", {"k": 3}, sensitive_hdrs, max_retries=0)
        assert r_get == {"method": "GET", "body_len": 0}
        assert "content-type" not in seen[-1][2]

        # 4) 已鉴权 HTTPS -> HTTP 降级（Header / URL 账密 / ?key=）全部拒跳
        with pytest.raises(ProviderHttpStatusError, match="降级"):
            await client.post_json("https://src.example/downgrade", {}, {"X-Api-Key": "ant-secret"}, max_retries=0)
        with pytest.raises(ProviderHttpStatusError, match="降级"):
            await client.post_json("https://bob:pw@src.example/downgrade", {}, {}, max_retries=0)
        with pytest.raises(ProviderHttpStatusError, match="降级"):
            await client.post_json("https://src.example/downgrade?key=secret-q", {}, {}, max_retries=0)

        # 未鉴权 HTTPS -> HTTP 允许跳转
        assert await client.post_json("https://src.example/downgrade", {}, {}, max_retries=0) == {"ok": "plain"}

        # 5) 初始非 http/https、重定向至 file://、缺 Location 与超过 5 跳全部拦截
        with pytest.raises(ValueError, match="仅支持 http/https"):
            await client.post_json("file:///etc/passwd", {}, {}, max_retries=0)
        with pytest.raises(ProviderHttpStatusError, match="非 http/https"):
            await client.post_json("https://src.example/bad-scheme", {}, {}, max_retries=0)
        with pytest.raises(ProviderHttpStatusError, match="Location"):
            await client.post_json("https://src.example/no-loc", {}, {}, max_retries=0)
        with pytest.raises(ProviderHttpStatusError, match="上限（5）"):
            await client.post_json("https://loop.example/0", {}, {}, max_retries=0)

    # 6) allow_cross_origin_redirects=False 直接拒绝跨源跳转
    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(_handler),
        allow_cross_origin_redirects=False,
    ) as strict_client:
        with pytest.raises(ProviderHttpStatusError, match="跨源重定向"):
            await strict_client.post_json("https://src.example/cross307", {"k": 4}, {}, max_retries=0)


# 验证 429 Retry-After 夹紧、5xx/瞬时网络错误重试、1024 字节错误体截断脱敏、httpx 异常 URL 脱敏与重试期 CancelledError 即时传播
async def test_provider_http_retry_redaction_and_cancelled_error_during_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    # 零等待记录退避秒数
    async def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    monkeypatch.setattr(http_mod.asyncio, "sleep", _fake_sleep)

    attempts = 0

    # 模拟连续 429（带 3.5 与超大 60 Retry-After）后成功
    def _retry_429(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "3.5"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(429, headers={"Retry-After": "60"}, text="still limited")
        return httpx.Response(200, json={"ok": True})

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_retry_429)) as client:
        assert await client.post_json("https://api.example/v1", {"a": 1}, {}, max_retries=2) == {"ok": True}
    assert sleeps == [3.5, 10.0]

    # 400 超大错误体截断 <= 1024 字节并脱敏 URL ?key= 与正文凭据，且绝不重试
    err_calls = 0
    oversized_secret = ("Bearer tok_leak_99 sk-secret999 " + ("A" * 2048)).encode("utf-8")

    # 返回带大错误体与敏感凭据的 401 响应
    def _fail_401(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal err_calls
        err_calls += 1
        return httpx.Response(401, stream=_AsyncChunks([oversized_secret]))

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_fail_401)) as client:
        with pytest.raises(ProviderHttpStatusError) as exc_info:
            await client.post_json(
                "https://alice:pw99@api.example/v1?key=fakeQuerySecret999",
                {},
                {},
                max_retries=2,
            )
    assert err_calls == 1
    err = exc_info.value
    assert err.status_code == 401
    assert len(err.body_preview.encode("utf-8")) <= 1024
    for secret in ("tok_leak_99", "sk-secret999", "fakeQuerySecret999", "alice:pw99"):
        assert secret not in str(err)
        assert secret not in err.url
        assert secret not in err.body_preview

    # httpx.TransportError 携带含敏感 URL 的异常文本时，重试耗尽抛出的异常与 build_stream_error 均必须脱敏并保类型
    sleeps.clear()
    net_calls = 0

    # 模拟含敏感 URL 的 ConnectError 与 ReadTimeout
    def _fail_connect(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal net_calls
        net_calls += 1
        raise httpx.ConnectError("dial failed https://u:pass123@api.example/v1?key=urlSecret777 Bearer btok88")

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_fail_connect)) as client:
        with pytest.raises(httpx.ConnectError) as conn_exc:
            await client.post_json("https://api.example/v1", {}, {}, max_retries=2)
    assert net_calls == 3
    assert sleeps == [0.5, 1.0]
    for leaked in ("pass123", "urlSecret777", "btok88"):
        assert leaked not in str(conn_exc.value)

    se_timeout = http_mod.build_stream_error(
        httpx.ReadTimeout("timed out https://api.example?key=timeoutKey888"),
        blocks=(),
        usage=None,
        started_at=time.perf_counter(),
    )
    assert se_timeout.error_kind == "timeout"
    assert "timeoutKey888" not in se_timeout.error_message

    se_net = http_mod.build_stream_error(
        ssl.SSLError("handshake failed sk-ssl999"),
        blocks=(),
        usage=None,
        started_at=time.perf_counter(),
    )
    assert se_net.error_kind == "network"
    assert "sk-ssl999" not in se_net.error_message

    # 重试退避睡眠期间被 task.cancel() 打断，CancelledError 必须立即穿透而非被吞或重试
    in_sleep = asyncio.Event()

    # 模拟可被取消的慢速退避睡眠
    async def _blocking_sleep(sec: float) -> None:
        del sec
        in_sleep.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(http_mod.asyncio, "sleep", _blocking_sleep)

    # 始终返回 503 触发退避等待
    def _always_503(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(503, text="busy")

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_always_503)) as client:
        task = asyncio.create_task(client.post_json("https://api.example/v1", {}, {}, max_retries=2))
        await asyncio.wait_for(in_sleep.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


# 验证 16 MiB 响应体上限、2 MiB 单行 SSE 防 OOM（跨块多字节 UTF-8 无损 + 无限无换行早停）与 aiter_sse_events 确定性关流
async def test_provider_http_body_and_sse_line_caps_and_aiter_sse_cleanup() -> None:
    assert http_mod.MAX_HTTP_RESPONSE_BODY_BYTES == 16 * 1024 * 1024
    assert http_mod.MAX_SSE_LINE_BYTES == 2 * 1024 * 1024

    yielded_chunks = 0

    # 模拟持续吐出无换行大块的恶意流
    class _EndlessStream(httpx.AsyncByteStream):
        # 逐块产出 32 字节无换行载荷
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal yielded_chunks
            for _ in range(500):
                yielded_chunks += 1
                yield b"z" * 32

        # 关闭流
        async def aclose(self) -> None:
            return None

    cjk_sse = 'data: {"text":"你好世界"}\n\n'.encode("utf-8")

    # 模拟超长 JSON 体、超长无换行 SSE 与跨块 UTF-8 SSE
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/big-cl":
            return httpx.Response(200, headers={"Content-Length": "500"}, stream=_AsyncChunks([b"a" * 500]))
        if request.url.path == "/big-stream":
            return httpx.Response(200, stream=_AsyncChunks([b"a" * 60, b"b" * 60]))
        if request.url.path == "/oom-sse":
            return httpx.Response(200, stream=_EndlessStream())
        if request.url.path == "/utf8-sse":
            return httpx.Response(200, stream=_AsyncChunks([cjk_sse[:17], cjk_sse[17:]]))
        return httpx.Response(404)

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(ValueError, match="响应体大小"):
            await client.post_json("https://api.example/big-cl", {}, {}, max_retries=0, max_bytes=100)
        with pytest.raises(ValueError, match="响应体大小"):
            await client.post_json("https://api.example/big-stream", {}, {}, max_retries=0, max_bytes=100)

        with pytest.raises(ValueError, match="SSE 单行长度超过上限"):
            async with contextlib.aclosing(
                client.post_stream("https://api.example/oom-sse", {}, {}, max_retries=0, max_line_bytes=100)
            ) as stream_it:
                _ = [line async for line in stream_it]
        assert yielded_chunks <= 5

        utf8_lines = [
            line
            async for line in client.post_stream("https://api.example/utf8-sse", {}, {}, max_retries=0, max_line_bytes=256)
        ]
        assert utf8_lines == ['data: {"text":"你好世界"}\n', "\n"]

    # aiter_sse_events 提前退出时确定性关闭内层异步生成器
    closed_flag: list[bool] = []

    # 追踪关闭状态的异步 SSE 行生成器
    async def _closing_lines() -> AsyncIterator[str]:
        try:
            yield 'data: {"a": 1}\n'
            yield "\n"
            yield 'data: {"b": 2}\n'
            yield "\n"
        finally:
            closed_flag.append(True)

    async with contextlib.aclosing(aiter_sse_events(_closing_lines())) as sse_it:
        first = await anext(sse_it)
        assert first == ("", '{"a": 1}')
    assert closed_flag == [True]


# 验证四大内置大模型翻译器在真实回环 asyncio HTTP 服务器上的端到端流式解析、原生 CancelledError 即时中断与 aclose() 所有权隔离
async def test_all_four_providers_real_loopback_http_streaming_cancellation_and_aclose() -> None:
    stall_reached = asyncio.Event()
    stall_release = asyncio.Event()

    # 最小真实回环 HTTP/1.1 SSE 服务端：按路径分别服务 OpenAI / Reasoner / Anthropic / Gemini 与挂起取消端点
    async def _handle_llm_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            header_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3.0)
            req_lines = header_bytes.decode("latin-1").split("\r\n")
            path = req_lines[0].split(" ", 2)[1]
            content_len = 0
            for ln in req_lines[1:]:
                if ln.lower().startswith("content-length:"):
                    content_len = int(ln.split(":", 1)[1].strip())
            if content_len > 0:
                await asyncio.wait_for(reader.readexactly(content_len), timeout=3.0)

            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()

            if path == "/openai/v1/chat/completions":
                chunks = [
                    'data: {"choices":[{"delta":{"role":"assistant","content":"hi "}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"openai"}}]}\n\n',
                    'data: {"choices":[],"usage":{"prompt_tokens":10,"prompt_cache_hit_tokens":4,"completion_tokens":2}}\n\n',
                    "data: [DONE]\n\n",
                ]
            elif path == "/reasoner/v1/chat/completions":
                chunks = [
                    'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"step1"}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"ans"}}]}\n\n',
                    "data: [DONE]\n\n",
                ]
            elif path == "/anth/v1/messages":
                chunks = [
                    'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":20,"cache_read_input_tokens":10,"cache_creation_input_tokens":5,"output_tokens":1}}}\n\n',
                    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi claude"}}\n\n',
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
                    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}\n\n',
                    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                ]
            elif path.startswith("/gem/v1beta/models/gemini-2.5-flash:streamGenerateContent"):
                chunks = [
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi gemini"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":30,"cachedContentTokenCount":12,"candidatesTokenCount":4}}\n\n',
                ]
            elif path == "/stall/v1/chat/completions":
                writer.write(b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n')
                await writer.drain()
                stall_reached.set()
                try:
                    await asyncio.wait_for(stall_release.wait(), timeout=5.0)
                except TimeoutError:
                    pass
                return
            else:
                chunks = []

            for frame in chunks:
                writer.write(frame.encode("utf-8"))
                await writer.drain()
        except (OSError, ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    server = await asyncio.start_server(_handle_llm_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    ctx = Context(messages=(UserMessage("hello"),))

    shared_http = AsyncProviderHttpClient(trust_env=False)
    reg = ApiProviderRegistry()
    oa_provider = OpenAICompletionsProvider(http_client=shared_http)
    rs_provider = OpenAIReasoningProvider(http_client=shared_http)
    anth_provider = AnthropicMessagesProvider(http_client=shared_http)
    gem_provider = GoogleGenAIProvider(http_client=shared_http)
    for prov in (oa_provider, rs_provider, anth_provider, gem_provider):
        reg.register(prov)

    try:
        # 1) 四家内置翻译器经真实回环 TCP/SSE 全部正常完成
        oa_reply = await ModelClient(
            ModelProfile(name="oa", api="openai-completions", base_url=f"{base}/openai/v1", model="gpt", api_key="sk-1"),
            registry=reg,
        ).complete(ctx)
        assert oa_reply.text == "hi openai"

        rs_events = [
            ev
            async for ev in rs_provider.stream(
                ModelProfile(name="rs", api="openai-reasoning", base_url=f"{base}/reasoner/v1", model="r1", api_key="sk-1"),
                ctx,
            )
        ]
        assert [e.text for e in rs_events if isinstance(e, ThinkingDelta)] == ["step1"]
        assert isinstance(rs_events[-1], StreamDone) and rs_events[-1].message.text == "ans"

        anth_reply = await ModelClient(
            ModelProfile(name="an", api="anthropic-messages", base_url=f"{base}/anth", model="claude", api_key="ant-1"),
            registry=reg,
        ).complete(ctx)
        assert anth_reply.text == "hi claude"

        gem_reply = await ModelClient(
            ModelProfile(name="gm", api="google-generative-ai", base_url=f"{base}/gem", model="gemini-2.5-flash", api_key="gm-1"),
            registry=reg,
        ).complete(ctx)
        assert gem_reply.text == "hi gemini"

        # 2) 真实回环流读中途 task.cancel()：必须毫秒级传播 CancelledError（绝不转 StreamError）且不污染 CacheMonitor
        monitor = CacheMonitor()
        tracked = monitor.wrap(
            ModelClient(
                ModelProfile(name="stall", api="openai-completions", base_url=f"{base}/stall/v1", model="gpt", api_key="sk-1"),
                registry=reg,
            ),
            session_key="stall-s",
        )
        got_deltas: list[str] = []

        # 消费流直到收到首段增量后卡在服务端，等待外部取消
        async def _run_stall() -> None:
            async with contextlib.aclosing(tracked.stream(ctx)) as it:
                async for ev in it:
                    if isinstance(ev, TextDelta):
                        got_deltas.append(ev.text)
                    assert not isinstance(ev, StreamError)

        t0 = time.monotonic()
        stall_task = asyncio.create_task(_run_stall())
        await asyncio.wait_for(stall_reached.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        stall_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stall_task
        assert time.monotonic() - t0 < 1.0
        assert got_deltas == ["first"]
        assert monitor.snapshot_index() == 0

        # 3) aclose_all() 不会误关外部注入的 shared_http；懒创建自有客户端的 provider 调用 aclose() 后彻底释放
        await reg.aclose_all()
        assert shared_http._client.is_closed is False

        owned_provider = OpenAICompletionsProvider()
        owned_provider._resolve_post_stream()
        assert owned_provider._owned_http_client is not None
        owned_client = owned_provider._owned_http_client
        await owned_provider.aclose()
        assert owned_provider._owned_http_client is None
        assert owned_client._client.is_closed is True
    finally:
        stall_release.set()
        await shared_http.aclose()
        server.close()
        await server.wait_closed()


# 验证 post_stream 首包前重试与流中异常脱敏、default_post_json/default_post_stream 真实回环调用及注册表/句柄生命周期边界
async def test_provider_http_post_stream_retries_default_helpers_and_registry_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_assistant.ai import (
        LLMNotConfigured,
        NoopModelClient,
        StreamStart,
        complete,
        default_post_json,
        default_post_stream,
        from_env,
    )

    sleeps: list[float] = []

    # 零等待记录退避秒数
    async def _fast_sleep(sec: float) -> None:
        sleeps.append(sec)

    monkeypatch.setattr(http_mod.asyncio, "sleep", _fast_sleep)

    # 1) post_stream 首包前遇 429 与 ConnectError 按退避重试后成功吐出 SSE；流中 ReadError 脱敏 URL 密钥
    stream_attempts = 0

    # 模拟第 1 次 429、第 2 次 ConnectError、第 3 次成功流式返回
    def _stream_retry_handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal stream_attempts
        stream_attempts += 1
        if stream_attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.2"}, text="limit")
        if stream_attempts == 2:
            raise httpx.ConnectError("connect fail https://api.example?key=streamRetrySecret")
        return httpx.Response(200, content=b'data: {"ok":1}\n\n')

    async with AsyncProviderHttpClient(transport=httpx.MockTransport(_stream_retry_handler)) as client:
        got = [line async for line in client.post_stream("https://api.example/s", {}, {}, max_retries=2)]
    assert got == ['data: {"ok":1}\n', "\n"]
    assert sleeps == [1.2, 1.0]

    # 流读阶段抛 httpx.ReadError 时必须脱敏其中敏感查询串
    class _FailingMidStream(httpx.AsyncByteStream):
        # 产出首块后抛含密钥的 ReadError
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: ok\n"
            raise httpx.ReadError("drop https://api.example?key=midDropSecret99")

        # 关闭流
        async def aclose(self) -> None:
            return None

    async with AsyncProviderHttpClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_FailingMidStream()))
    ) as client:
        with pytest.raises(httpx.ReadError) as mid_exc:
            _ = [line async for line in client.post_stream("https://api.example/mid", {}, {}, max_retries=0)]
    assert "midDropSecret99" not in str(mid_exc.value)

    # 2) default_post_json 与 default_post_stream 端到端走真实本地回环 HTTP 服务器
    async def _loopback_echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            hdrs = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
            lines = hdrs.decode("latin-1").split("\r\n")
            path = lines[0].split(" ", 2)[1]
            cl = next((int(ln.split(":", 1)[1].strip()) for ln in lines[1:] if ln.lower().startswith("content-length:")), 0)
            body = await asyncio.wait_for(reader.readexactly(cl), timeout=2.0) if cl > 0 else b"{}"
            if path == "/json":
                payload = json.dumps({"echo": json.loads(body.decode("utf-8"))}).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + payload
                )
            else:
                sse = b'data: {"v":1}\n\n'
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + sse)
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    srv = await asyncio.start_server(_loopback_echo, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    try:
        j_out = await default_post_json(f"http://127.0.0.1:{port}/json", {"x": 42}, {}, max_retries=0)
        assert j_out == {"echo": {"x": 42}}
        s_out = [line async for line in default_post_stream(f"http://127.0.0.1:{port}/sse", {}, {}, max_retries=0)]
        assert s_out == ['data: {"v":1}\n', "\n"]
    finally:
        srv.close()
        await srv.wait_closed()

    # 3) ApiProviderRegistry / ModelClient / NoopModelClient / from_env 边界与 aclose_all 去重
    closed_calls: list[str] = []

    # 仅吐出 StreamStart 而不吐出 StreamDone 的异常探针翻译器
    class _TruncatedProvider:
        api = "trunc-api"

        # 仅产出 StreamStart 后提前结束
        async def stream(self, model: ModelProfile, context: Context, options=None) -> AsyncIterator[object]:
            del model, context, options
            yield StreamStart()

        # 记录关闭次数
        async def aclose(self) -> None:
            closed_calls.append(self.api)

    # 校验非法注册与空 api 标识拦截
    reg = ApiProviderRegistry({"trunc": _TruncatedProvider()})
    with pytest.raises(TypeError):
        reg.register(object())  # type: ignore[arg-type]

    # 空 api 翻译器
    class _BlankApiProvider:
        api = "   "

        # 空流
        async def stream(self, model: ModelProfile, context: Context, options=None) -> AsyncIterator[object]:
            del model, context, options
            if False:
                yield StreamStart()

        # 空关闭
        async def aclose(self) -> None:
            return None

    with pytest.raises(ValueError, match="不能为空"):
        reg.register(_BlankApiProvider())

    copied = reg.copy()
    assert copied.available() == ["trunc-api"]
    # 同一实例重复挂在两个键下时 aclose_all 仅关闭一次
    prov_inst = reg.resolve("trunc-api")
    reg._providers["alias-trunc"] = prov_inst
    await reg.aclose_all()
    assert closed_calls == ["trunc-api"]

    # 4) aclose_all 单翻译器关闭失败时必须隔离异常并继续释放其余连接池（单错原样抛出、多错打包 ExceptionGroup）
    iso_events: list[str] = []

    # 关闭阶段可选抛错的隔离探针翻译器
    class _IsoCloseProvider:
        # 初始化协议名与可选关闭异常
        def __init__(self, api_name: str, exc: Exception | None = None) -> None:
            self.api = api_name
            self._exc = exc

        # 空异步流占位
        async def stream(self, model: ModelProfile, context: Context, options=None) -> AsyncIterator[object]:
            del model, context, options
            if False:
                yield StreamStart()

        # 记录关闭顺序并在配置异常时抛错
        async def aclose(self) -> None:
            iso_events.append(self.api)
            if self._exc is not None:
                raise self._exc

    iso_single = ApiProviderRegistry()
    iso_single.register(_IsoCloseProvider("fail-1", RuntimeError("boom-1")))
    iso_single.register(_IsoCloseProvider("ok-2"))
    with pytest.raises(RuntimeError, match="boom-1"):
        await iso_single.aclose_all()
    assert iso_events == ["fail-1", "ok-2"]

    iso_events.clear()
    iso_multi = ApiProviderRegistry()
    iso_multi.register(_IsoCloseProvider("fail-a", RuntimeError("boom-a")))
    iso_multi.register(_IsoCloseProvider("ok-mid"))
    iso_multi.register(_IsoCloseProvider("fail-b", ValueError("boom-b")))
    with pytest.raises(ExceptionGroup) as eg_info:
        await iso_multi.aclose_all()
    assert iso_events == ["fail-a", "ok-mid", "fail-b"]
    assert [type(e) for e in eg_info.value.exceptions] == [RuntimeError, ValueError]

    trunc_profile = ModelProfile(name="t", api="trunc-api", base_url="https://x/v1", model="m", api_key="k")
    with pytest.raises(RuntimeError, match="未收到 StreamDone"):
        await complete(trunc_profile, Context(messages=(UserMessage("q"),)), registry=reg)

    mc = ModelClient(profile=trunc_profile, registry=reg)
    assert mc.model == "m" and mc.api == "trunc-api"
    with pytest.raises(RuntimeError, match="未收到 StreamDone"):
        await mc.complete(Context(messages=(UserMessage("q"),)))
    await mc.aclose()

    noop = NoopModelClient()
    with pytest.raises(LLMNotConfigured):
        noop.stream(Context(messages=(UserMessage("q"),)))
    await noop.aclose()

    assert isinstance(from_env({"LLM_MODE": "off"}), NoopModelClient)
    env_client = from_env(
        {
            "LLM_MODE": "on",
            "LLM_API": "openai-completions",
            "LLM_API_KEY": "sk-env",
            "LLM_MODEL": "gpt-env",
            "LLM_TEMPERATURE": "0.4",
            "LLM_MAX_TOKENS": "1024",
            "LLM_CONTEXT_WINDOW": "32000",
            "LLM_REASONING": "low",
            "LLM_CACHE_RETENTION": "long",
        }
    )
    assert isinstance(env_client, ModelClient)
    assert env_client.profile.max_tokens == 1024
    assert env_client.profile.context_window == 32000
    assert env_client.profile.reasoning == "low"
    assert env_client.profile.cache_retention == "long"


# 验证翻译器自有 HTTP 连接池跨事件循环自愈与 ToolsConfig 应用级连接池隔离，防止 Event loop is closed 与套接字泄漏
def test_provider_owned_http_client_recovers_across_event_loops_and_scopes_to_app(
    tmp_path: Path,
) -> None:
    from personal_assistant.ai import default_registry
    from personal_assistant.ai.providers import (
        AnthropicMessagesProvider,
        GoogleGenAIProvider,
        OpenAICompletionsProvider,
    )
    from personal_assistant.assistant.commands import ToolsConfig

    providers = (
        OpenAICompletionsProvider(),
        AnthropicMessagesProvider(),
        GoogleGenAIProvider(),
    )

    # 在旧事件循环中懒创建自有 HTTP 连接池并记录实例引用
    async def _touch_on_loop_1() -> list[AsyncProviderHttpClient]:
        created: list[AsyncProviderHttpClient] = []
        for prov in providers:
            prov._resolve_post_stream()
            assert prov._owned_http_client is not None
            created.append(prov._owned_http_client)
        return created

    loop1_clients = asyncio.run(_touch_on_loop_1())

    # 在新事件循环中复用同一翻译器实例必须自动重建新连接池并能干净关闭，不得复燃旧循环引用
    async def _recover_on_loop_2() -> None:
        for prov, old_client in zip(providers, loop1_clients, strict=True):
            prov._resolve_post_stream()
            assert prov._owned_http_client is not None
            assert prov._owned_http_client is not old_client
            assert not prov._owned_http_client.is_closed
            await prov.aclose()
            assert prov._owned_http_client is None

    asyncio.run(_recover_on_loop_2())

    # 验证 build_provider_registry(http_client=...) 为应用级内建翻译器绑定专属连接池且不污染全局默认注册表
    async def _verify_scoped_registry() -> None:
        tcfg = ToolsConfig.empty(tmp_path)
        default_openai = default_registry().resolve("openai-completions")
        async with AsyncProviderHttpClient() as app_http:
            scoped = tcfg.build_provider_registry(http_client=app_http)
            scoped_openai = scoped.resolve("openai-completions")
            assert scoped_openai is not default_openai
            assert isinstance(scoped_openai, OpenAICompletionsProvider)
            assert scoped_openai.http_client is app_http
            assert isinstance(default_openai, OpenAICompletionsProvider)
            assert default_openai.http_client is None
        assert app_http.is_closed is True

    asyncio.run(_verify_scoped_registry())
