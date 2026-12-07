"""ADR 0003 精简异步基座行为冒烟测试：验证 pytest-asyncio 自动模式与 aiosqlite / starlette / httpx / 裸 uvicorn 真实协作与无死锁退场。"""
from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator

import aiosqlite
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


# 验证 pytest-asyncio 自动模式驱动真实异步路由：内存 aiosqlite 读写 + Starlette JSON/SSE 路由经 httpx.ASGITransport 端到端通过
async def test_async_foundation_aiosqlite_starlette_httpx_end_to_end() -> None:
    # 内存 SQLite 异步建表、写入并回读，作为 Starlette 路由数据来源
    async def handle_items(request: Request) -> JSONResponse:
        del request
        async with aiosqlite.connect(":memory:") as db:
            await db.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, title TEXT NOT NULL)")
            await db.execute("INSERT INTO notes (title) VALUES (?)", ("adr-0003-async",))
            await db.commit()
            async with db.execute("SELECT id, title FROM notes ORDER BY id") as cursor:
                rows = [{"id": row[0], "title": row[1]} async for row in cursor]
        return JSONResponse({"items": rows})

    # 生成两条 SSE 事件帧，验证原生异步流式响应在 ASGI 传输层完整到达
    async def handle_events(request: Request) -> StreamingResponse:
        del request

        # 异步产出标准 SSE 数据帧
        async def event_stream() -> AsyncIterator[bytes]:
            yield b"event: ping\ndata: step-1\n\n"
            await asyncio.sleep(0)
            yield b"event: done\ndata: step-2\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    app = Starlette(
        routes=[
            Route("/items", handle_items),
            Route("/events", handle_events),
        ]
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp_items = await client.get("/items")
        assert resp_items.status_code == 200
        assert resp_items.json() == {"items": [{"id": 1, "title": "adr-0003-async"}]}

        chunks: list[str] = []
        async with client.stream("GET", "/events") as resp_events:
            assert resp_events.status_code == 200
            assert resp_events.headers["content-type"].startswith("text/event-stream")
            async for line in resp_events.aiter_lines():
                if line:
                    chunks.append(line)
        assert chunks == ["event: ping", "data: step-1", "event: done", "data: step-2"]


# 验证裸 uvicorn（纯标准库 asyncio 循环 + 纯 Python h11）在单线程内真实启动回环 HTTP 服务、响应请求并优雅退场
async def test_async_foundation_bare_uvicorn_loopback_serve_and_shutdown() -> None:
    # 最小健康检查 ASGI 端点
    async def handle_health(request: Request) -> JSONResponse:
        del request
        return JSONResponse({"ok": True, "runtime": "asyncio-h11"})

    app = Starlette(routes=[Route("/health", handle_health)])
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    sock.setblocking(False)
    port = sock.getsockname()[1]

    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        loop="asyncio",
        http="h11",
        lifespan="off",
        access_log=False,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    # 单线程事件循环测试中禁用全局信号处理器覆写，确保与 pytest 进程完全隔离
    server.install_signal_handlers = lambda: None
    serve_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        deadline = asyncio.get_running_loop().time() + 5.0
        while not server.started:
            if serve_task.done():
                await serve_task
                raise AssertionError("uvicorn server exited before becoming ready")
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError("uvicorn server startup timed out")
            await asyncio.sleep(0.01)

        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
            resp = await client.get(f"http://127.0.0.1:{port}/health")
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "runtime": "asyncio-h11"}
    finally:
        server.should_exit = True
        await asyncio.wait_for(serve_task, timeout=5.0)
        sock.close()
