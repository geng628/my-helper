"""共享异步安全网络底座（personal_assistant/shared/net_http.py）单元测试与真实回环 TCP/TLS 集成测试。"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import shutil
import socket
import ssl
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpcore
import httpx
import pytest

from personal_assistant.shared import net_http
from personal_assistant.shared.net_http import (
    MAX_HTTP_RESPONSE_BODY_BYTES,
    MAX_SSE_LINE_BYTES,
    SENSITIVE_REDIRECT_HEADERS,
    AsyncSafeHttpClient,
    PinnedSSRFBackend,
    SafeHttpStatusError,
    async_resolve_and_validate_public_url,
    async_validate_public_url,
    iter_bounded_utf8_lines,
    resolve_and_validate_public_url,
)


# 构造固定返回指定公网 IP 的异步 DNS 解析桩
def _make_async_dns(
    ip_map: dict[str, list[str]],
    *,
    calls: list[tuple[str, int]] | None = None,
):
    # 按主机名返回 getaddrinfo 格式五元组列表并记录解析次数
    async def _resolve(host: str, port: int) -> list[tuple[object, ...]]:
        if calls is not None:
            calls.append((host, port))
        ips = ip_map.get(host, ["93.184.216.34"])
        out: list[tuple[object, ...]] = []
        for ip_str in ips:
            family = socket.AF_INET6 if ":" in ip_str else socket.AF_INET
            sockaddr = (ip_str, port, 0, 0) if family == socket.AF_INET6 else (ip_str, port)
            out.append((family, socket.SOCK_STREAM, 6, "", sockaddr))
        return out

    return _resolve


# 构造按块产出指定字节切片的异步响应流，供有界行读与截断边界测试复用
class _ChunkedAsyncStream(httpx.AsyncByteStream):
    # 保存分块字节序列
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    # 逐块异步产出字节流
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    # 关闭流
    async def aclose(self) -> None:
        return None


# 生成含多主机 SAN 的临时自签名 EC 证书与私钥，用于真实回环 TLS SNI 与证书主机名校验测试
def _generate_loopback_tls_cert(tmp_path: Path, dns_names: tuple[str, ...]) -> tuple[Path, Path]:
    openssl_bin = shutil.which("openssl")
    if openssl_bin is None:
        pytest.skip("当前测试环境缺少 openssl，跳过真实 TLS 证书校验测试")
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    san = ",".join(f"DNS:{name}" for name in dns_names)
    subprocess.run(
        [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            f"/CN={dns_names[0]}",
            "-addext",
            f"subjectAltName={san}",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return cert_path, key_path


# 验证 NFKC -> IDNA 归一顺序、全角句号、非规范 IPv4、allow_fake_ip、混杂私网记录与协议/端口守卫
async def test_async_resolve_blocks_noncanonical_ipv4_idna_fullwidth_and_local_suffixes() -> None:
    # 模拟始终解析为 Fake-IP 198.18.0.1 的同步与异步 DNS 解析桩
    def _sync_fake_dns(host: str, port: int) -> list[tuple[object, ...]]:
        del host
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.1", port))]

    async_fake_dns = _make_async_dns({"public.example": ["198.18.0.1"]})

    # 1) 各类非规范 IPv4 字面量（短格式/整数/十六进制/八进制/尾点/前导零/IPv4-mapped IPv6/全角句号）在 allow_fake_ip=True 下全部阻断
    for bad_url in (
        "http://198.18.1/",
        "http://198.1179649/",
        "http://3323068417/",
        "http://0xc6120001/",
        "http://0xc6.0x12.0x00.0x01/",
        "http://0306.022.0.1/",
        "http://198.18.0.1./",
        "http://198.018.0.1/",
        "http://[::ffff:198.18.0.1]/",
        "http://198。18。0。1/",
        "http://198。18。1/",
        "http://0306。022。0。1/",
        "http://0xc6120001。/",
        "http://198｡18｡0｡1/",
    ):
        with pytest.raises(ValueError, match="SSRF|非公网"):
            await async_resolve_and_validate_public_url(bad_url, resolve_dns=_sync_fake_dns, allow_fake_ip=True)
        with pytest.raises(ValueError, match="SSRF|非公网"):
            resolve_and_validate_public_url(bad_url, resolve_dns=_sync_fake_dns, allow_fake_ip=True)

    # 2) 全角句号与常规本机/内网后缀全部拦截
    for bad_local in (
        "http://foo.internal。/",
        "http://foo.local。/",
        "http://foo。localhost/",
        "http://localhost。/",
        "http://svc.internal/metrics",
    ):
        with pytest.raises(ValueError, match="本机|内网"):
            await async_resolve_and_validate_public_url(bad_local, resolve_dns=async_fake_dns, allow_fake_ip=True)

    # 3) 私网、回环、云元数据、多播、NAT64、6to4 与 Teredo 地址全部拒绝
    for bad_ip_url in (
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[64:ff9b::93.184.216.34]/",
        "http://[2002:5db8:d822::1]/",
        "http://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]/",
        "http://224.0.0.1/",
    ):
        with pytest.raises(ValueError, match="SSRF|非公网"):
            await async_resolve_and_validate_public_url(bad_ip_url, allow_fake_ip=True)

    # 4) 混杂解析结果（同时含公网 IP 与私网 IP）必须全量拒绝
    mixed_dns = _make_async_dns({"dual.example": ["93.184.216.34", "10.0.0.2"]})
    with pytest.raises(ValueError, match="SSRF|非公网"):
        await async_resolve_and_validate_public_url("https://dual.example/a", resolve_dns=mixed_dns)

    # 5) 真实域名在 allow_fake_ip=True 下允许 Fake-IP，关闭时拒绝
    clean_url, host, port, pinned = await async_resolve_and_validate_public_url(
        "https://public.example/ok",
        resolve_dns=async_fake_dns,
        allow_fake_ip=True,
    )
    assert (clean_url, host, port, pinned) == ("https://public.example/ok", "public.example", 443, "198.18.0.1")
    with pytest.raises(ValueError, match="SSRF|非公网"):
        await async_resolve_and_validate_public_url(
            "https://public.example/ok",
            resolve_dns=async_fake_dns,
            allow_fake_ip=False,
        )

    # 6) 非 http/https 协议、空串、控制字符与非法端口全部拒绝；公开 IDN 正确归一为 punycode
    for malformed in ("", "file:///etc/passwd", "ftp://public.example/x", "http://public.example/\r\nX: 1", "http://public.example:0/"):
        with pytest.raises(ValueError):
            await async_validate_public_url(malformed, resolve_dns=async_fake_dns)

    idn_dns = _make_async_dns({"xn--bcher-kva.example": ["93.184.216.34"]})
    _, idn_host, idn_port, idn_ip = await async_resolve_and_validate_public_url(
        "https://bücher.example/路径?q=中文",
        resolve_dns=idn_dns,
    )
    assert (idn_host, idn_port, idn_ip) == ("xn--bcher-kva.example", 443, "93.184.216.34")


# 验证真实回环 TCP 上 PinnedSSRFTransport 单次 DNS 解析零 TOCTOU、保留逻辑 Host 头且禁用 keepalive 杜绝同 IP 跨站池碰撞
async def test_pinned_ssrf_transport_real_tcp_single_dns_lookup_host_header_and_zero_pool_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests: list[tuple[int, str, str]] = []
    conn_counter = 0

    # 最小回环 HTTP/1.1 服务端：记录每个物理 TCP 连接编号、Host 头与请求路径
    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal conn_counter
        conn_counter += 1
        cid = conn_counter
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3.0)
            lines = raw.decode("latin-1").split("\r\n")
            req_line = lines[0]
            path = req_line.split(" ", 2)[1]
            host_hdr = ""
            for ln in lines[1:]:
                if ln.lower().startswith("host:"):
                    host_hdr = ln.split(":", 1)[1].strip()
                    break
            seen_requests.append((cid, host_hdr, path))
            body = json.dumps({"conn_id": cid, "host": host_hdr, "path": path}).encode("utf-8")
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n".encode("ascii")
                + b"\r\n"
                + body
            )
            writer.write(resp)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(_handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    # 先在未打补丁状态下验证 PinnedSSRFBackend 缺省 fail-closed 拦死 127.0.0.1 与 Unix 域套接字
    raw_backend = PinnedSSRFBackend()
    with pytest.raises(httpcore.ConnectError, match="SSRF|非公网"):
        await raw_backend.connect_tcp("127.0.0.1", port)
    with pytest.raises(httpcore.ConnectError, match="Unix"):
        await raw_backend.connect_unix_socket("/tmp/nonexistent.sock")

    # 仅在本次回环连通用例中放行 127.0.0.1，以真实跑通全链路 DNS Pinning TCP 传输
    orig_is_public = net_http.is_public_ip

    # 允许 127.0.0.1 以验证回环真实套接字直连，同时保持其余地址校验不变
    def _allow_loopback_for_test(
        ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
        *,
        is_literal_ip: bool = False,
        allow_fake_ip: bool = False,
    ) -> bool:
        if str(ip_obj) == "127.0.0.1":
            return True
        return orig_is_public(ip_obj, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip)

    monkeypatch.setattr(net_http, "is_public_ip", _allow_loopback_for_test)
    dns_calls: list[tuple[str, int]] = []
    dns_resolver = _make_async_dns(
        {"host-a.example": ["127.0.0.1"], "host-b.example": ["127.0.0.1"]},
        calls=dns_calls,
    )

    try:
        async with AsyncSafeHttpClient(resolve_dns=dns_resolver) as client:
            r1 = await client.get(f"http://host-a.example:{port}/alpha", timeout=5.0)
            r2 = await client.get(f"http://host-b.example:{port}/beta", timeout=5.0)
    finally:
        server.close()
        await server.wait_closed()

    # 精确验证：每跳仅触发 1 次 DNS 解析（零二次解析 TOCTOU）、逻辑 Host 保留、同 IP 不同 Host 走独立 TCP 连接（零池碰撞）
    assert dns_calls == [("host-a.example", port), ("host-b.example", port)]
    assert json.loads(r1.body.decode("utf-8")) == {"conn_id": 1, "host": f"host-a.example:{port}", "path": "/alpha"}
    assert json.loads(r2.body.decode("utf-8")) == {"conn_id": 2, "host": f"host-b.example:{port}", "path": "/beta"}
    assert len({row[0] for row in seen_requests}) == 2


# 验证真实回环 TLS：PinnedSSRFTransport 传递逻辑主机名 SNI 并通过 X.509 证书校验，且 TLS 慢握手可被 CancelledError 毫秒级打断
async def test_pinned_ssrf_transport_real_tls_sni_hostname_and_instant_cancelled_error_on_tarpit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cert_path, key_path = _generate_loopback_tls_cert(tmp_path, ("sni-alpha.example", "sni-beta.example"))
    observed_sni: list[str | None] = []
    observed_hosts: list[str] = []

    server_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ssl.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

    # 在 TLS ClientHello 阶段记录客户端发出的真实 SNI 逻辑主机名
    def _on_sni(ssl_sock: ssl.SSLObject, server_name: str | None, ctx: ssl.SSLContext) -> None:
        del ssl_sock, ctx
        observed_sni.append(server_name)

    server_ssl.sni_callback = _on_sni

    # 真实 HTTPS 回环服务端
    async def _handle_tls(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3.0)
            lines = raw.decode("latin-1").split("\r\n")
            host_hdr = next((ln.split(":", 1)[1].strip() for ln in lines[1:] if ln.lower().startswith("host:")), "")
            observed_hosts.append(host_hdr)
            body = f"tls:{host_hdr}".encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                + f"Content-Length: {len(body)}\r\n".encode("ascii")
                + b"\r\n"
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    tls_server = await asyncio.start_server(_handle_tls, "127.0.0.1", 0, ssl=server_ssl)
    tls_port = tls_server.sockets[0].getsockname()[1]

    client_ssl = ssl.create_default_context(cafile=str(cert_path))
    client_ssl.check_hostname = True
    client_ssl.verify_mode = ssl.CERT_REQUIRED

    orig_is_public = net_http.is_public_ip
    monkeypatch.setattr(
        net_http,
        "is_public_ip",
        lambda ip_obj, *, is_literal_ip=False, allow_fake_ip=False: (
            True if str(ip_obj) == "127.0.0.1" else orig_is_public(ip_obj, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip)
        ),
    )

    dns_resolver = _make_async_dns(
        {
            "sni-alpha.example": ["127.0.0.1"],
            "sni-beta.example": ["127.0.0.1"],
            "wrong-host.example": ["127.0.0.1"],
            "tarpit.example": ["127.0.0.1"],
        }
    )

    try:
        async with AsyncSafeHttpClient(resolve_dns=dns_resolver, ssl_context=client_ssl) as client:
            r_a = await client.get(f"https://sni-alpha.example:{tls_port}/a", timeout=5.0)
            r_b = await client.get(f"https://sni-beta.example:{tls_port}/b", timeout=5.0)
            assert r_a.body == f"tls:sni-alpha.example:{tls_port}".encode("utf-8")
            assert r_b.body == f"tls:sni-beta.example:{tls_port}".encode("utf-8")
            assert observed_sni == ["sni-alpha.example", "sni-beta.example"]
            assert observed_hosts == [f"sni-alpha.example:{tls_port}", f"sni-beta.example:{tls_port}"]

            # 证书 SAN 不包含 wrong-host.example 时，X.509 主机名校验必须真实失败而非被跳过
            with pytest.raises(httpx.ConnectError):
                await client.get(f"https://wrong-host.example:{tls_port}/bad", timeout=5.0)
    finally:
        tls_server.close()
        await tls_server.wait_closed()

    # 真实 TLS Tarpit（接受 TCP 后永不回复 ServerHello）：task.cancel() 必须毫秒级传播 CancelledError
    accepted_evt = asyncio.Event()
    release_evt = asyncio.Event()

    # 模拟接受 TCP 连接但永不完成 TLS 握手的慢速陷阱服务端
    async def _handle_tarpit(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        del reader
        accepted_evt.set()
        try:
            await asyncio.wait_for(release_evt.wait(), timeout=5.0)
        except TimeoutError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    tarpit_server = await asyncio.start_server(_handle_tarpit, "127.0.0.1", 0)
    tarpit_port = tarpit_server.sockets[0].getsockname()[1]
    try:
        async with AsyncSafeHttpClient(resolve_dns=dns_resolver, ssl_context=client_ssl) as client:
            t0 = time.monotonic()
            task = asyncio.create_task(client.get(f"https://tarpit.example:{tarpit_port}/hang", timeout=10.0))
            await asyncio.wait_for(accepted_evt.wait(), timeout=2.0)
            await asyncio.sleep(0.03)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0
    finally:
        release_evt.set()
        tarpit_server.close()
        await tarpit_server.wait_closed()


# 验证显式 5 跳重定向守卫：跨源剥离全部 6 类敏感头、拒绝已鉴权 HTTPS->HTTP 降级、尊重 allow_cross_origin_redirects 与状态码异常
async def test_async_safe_http_client_redirects_header_stripping_downgrade_and_cross_origin_guard() -> None:
    assert SENSITIVE_REDIRECT_HEADERS == frozenset(
        {"authorization", "proxy-authorization", "x-subscription-token", "cookie", "x-api-key", "x-goog-api-key"}
    )
    dns_calls: list[str] = []
    base_dns = _make_async_dns(
        {
            "a.example": ["93.184.216.34"],
            "b.example": ["93.184.216.35"],
            "loop.example": ["93.184.216.36"],
        }
    )

    # 记录每跳域名解析并模拟外部未解析域名
    async def dns(host: str, port: int) -> list[tuple[object, ...]]:
        dns_calls.append(host)
        return await base_dns(host, port)

    seen_headers: list[tuple[str, dict[str, str]]] = []

    # 模拟多场景重定向路由的 MockTransport
    def _handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        seen_headers.append((url_str, {k.lower(): v for k, v in request.headers.items()}))
        if url_str == "https://a.example/same":
            return httpx.Response(302, headers={"Location": "/same-final"})
        if url_str == "https://a.example/same-final":
            return httpx.Response(200, text="same-ok", headers={"Content-Type": "text/plain"})
        if url_str == "https://a.example/cross":
            return httpx.Response(302, headers={"Location": "https://b.example/landed"})
        if url_str == "https://a.example/cross-nx":
            return httpx.Response(302, headers={"Location": "https://nxdomain.example/leak"})
        if url_str == "https://b.example/landed":
            return httpx.Response(200, text="cross-ok", headers={"Content-Type": "text/plain"})
        if request.url.scheme == "https" and request.url.host == "a.example" and request.url.path == "/downgrade":
            return httpx.Response(302, headers={"Location": "http://a.example/plain"})
        if url_str == "https://a.example/downgrade-nx":
            return httpx.Response(302, headers={"Location": "http://nxdomain.example/plain"})
        if url_str == "http://a.example/plain":
            return httpx.Response(200, text="plain-ok")
        if url_str == "https://a.example/bad-scheme":
            return httpx.Response(302, headers={"Location": "file:///etc/passwd"})
        if url_str == "https://a.example/ssrf-redir":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
        if url_str == "https://a.example/no-loc":
            return httpx.Response(302)
        if url_str.startswith("https://loop.example/hop"):
            hop_n = int(url_str.rsplit("/", 1)[-1].replace("hop", ""))
            return httpx.Response(302, headers={"Location": f"https://loop.example/hop{hop_n + 1}"})
        if url_str == "https://a.example/fail404":
            return httpx.Response(404, text="missing")
        return httpx.Response(500, text="unexpected")

    all_sensitive = {
        "Authorization": "Bearer secret-tok",
        "Proxy-Authorization": "Basic cHJveHk=",
        "X-Subscription-Token": "brave-tok",
        "Cookie": "sid=xyz",
        "X-Api-Key": "ant-tok",
        "X-Goog-Api-Key": "goog-tok",
        "X-Trace": "keep-me",
    }

    async with AsyncSafeHttpClient(resolve_dns=dns, transport=httpx.MockTransport(_handler)) as client:
        # 1) 同源重定向保留鉴权头
        r_same = await client.get("https://a.example/same", headers=all_sensitive)
        assert r_same.body == b"same-ok"
        assert seen_headers[-1][1]["authorization"] == "Bearer secret-tok"
        assert seen_headers[-1][1]["x-api-key"] == "ant-tok"

        # 2) 跨源重定向必须剥离全部 6 类敏感鉴权头与调用方显式 Host 头，同时保留安全自定义头
        seen_headers.clear()
        r_cross = await client.get("https://a.example/cross", headers={**all_sensitive, "Host": "a.example"})
        assert r_cross.body == b"cross-ok"
        assert r_cross.url == "https://b.example/landed"
        landed_hdrs = seen_headers[-1][1]
        for secret_hdr in SENSITIVE_REDIRECT_HEADERS:
            assert secret_hdr not in landed_hdrs
        assert landed_hdrs["host"] == "b.example"
        assert landed_hdrs["x-trace"] == "keep-me"

        # 3) allow_cross_origin_redirects=False 在 DNS 解析前直接拒绝跨源跳转，零 DNS 侧信道且绝不发包
        seen_headers.clear()
        dns_calls.clear()
        with pytest.raises(ValueError, match="跨源重定向"):
            await client.get("https://a.example/cross-nx", allow_cross_origin_redirects=False)
        assert len(seen_headers) == 1
        assert "nxdomain.example" not in dns_calls

        # 4) 已鉴权请求（经 Header / URL 账密 / ?key= 查询串）HTTPS -> HTTP 降级在 DNS 解析前即拦死
        dns_calls.clear()
        with pytest.raises(ValueError, match="降级"):
            await client.get("https://a.example/downgrade-nx", headers={"Authorization": "Bearer tok"})
        assert "nxdomain.example" not in dns_calls
        with pytest.raises(ValueError, match="降级"):
            await client.get("https://a.example/downgrade", headers={"Authorization": "Bearer tok"})
        with pytest.raises(ValueError, match="降级"):
            await client.get("https://alice:pw@a.example/downgrade")
        with pytest.raises(ValueError, match="降级"):
            await client.get("https://a.example/downgrade?key=secret-q")

        # 无鉴权 HTTPS -> HTTP 允许跳转
        r_plain = await client.get("https://a.example/downgrade")
        assert r_plain.body == b"plain-ok"

        # 5) 重定向至非 http/https 协议或私网地址在发包前立即拦截
        seen_headers.clear()
        with pytest.raises(ValueError, match="http 或 https"):
            await client.get("https://a.example/bad-scheme")
        assert len(seen_headers) == 1

        seen_headers.clear()
        with pytest.raises(ValueError, match="SSRF|非公网"):
            await client.get("https://a.example/ssrf-redir")
        assert len(seen_headers) == 1

        # 6) 缺 Location、超过 5 跳与 >= 400 状态码均准确抛错
        with pytest.raises(ValueError, match="Location"):
            await client.get("https://a.example/no-loc")
        with pytest.raises(ValueError, match="上限（5）"):
            await client.get("https://loop.example/hop0")
        with pytest.raises(SafeHttpStatusError) as status_exc:
            await client.get("https://a.example/fail404")
        assert status_exc.value.status_code == 404
        assert status_exc.value.url == "https://a.example/fail404"


# 验证 16 MiB 响应体硬上限、2 MiB 单行 SSE 防 OOM、post_json 禁跳、慢滴水总超时与流式读即时 CancelledError
async def test_async_safe_http_client_body_caps_sse_line_cap_post_json_and_slow_drip_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dns = _make_async_dns({"api.example": ["93.184.216.34"]})

    # 模拟体量边界与 POST JSON 行为的 MockTransport
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/json":
            data = json.loads(request.content.decode("utf-8"))
            assert request.headers["content-type"] == "application/json"
            return httpx.Response(200, json={"echo": data["q"]})
        if request.method == "POST" and request.url.path == "/redir":
            return httpx.Response(307, headers={"Location": "https://api.example/json"})
        if request.url.path == "/declared-big":
            return httpx.Response(200, headers={"Content-Length": "1024"}, stream=_ChunkedAsyncStream([b"x" * 1024]))
        if request.url.path == "/stream-big":
            return httpx.Response(200, stream=_ChunkedAsyncStream([b"a" * 40, b"b" * 40, b"c" * 40]))
        return httpx.Response(200, text="ok")

    async with AsyncSafeHttpClient(resolve_dns=dns, transport=httpx.MockTransport(_handler)) as client:
        # 1) 超过 16 MiB 全局硬上限的 max_bytes 参数直接拒绝
        with pytest.raises(ValueError, match="硬上限"):
            await client.get("https://api.example/ok", max_bytes=MAX_HTTP_RESPONSE_BODY_BYTES + 1)

        # 2) strict_max_bytes=True 同时拦截超大 Content-Length 与无 Content-Length 溢出流
        with pytest.raises(ValueError, match="超过上限"):
            await client.get("https://api.example/declared-big", max_bytes=100, strict_max_bytes=True)
        with pytest.raises(ValueError, match="超过上限"):
            await client.get("https://api.example/stream-big", max_bytes=100, strict_max_bytes=True)

        # 3) strict_max_bytes=False 按上限截断并标记 truncated=True
        r_trunc = await client.get("https://api.example/stream-big", max_bytes=100, strict_max_bytes=False)
        assert len(r_trunc.body) == 100
        assert r_trunc.truncated is True

        # 4) post_json 正常返回 JSON 字典并拒绝任何 3xx 自动重定向
        res_post = await client.post_json("https://api.example/json", {"q": "hello"})
        assert res_post == {"echo": "hello"}
        with pytest.raises(ValueError, match="不允许自动重定向"):
            await client.post_json("https://api.example/redir", {"q": "hello"})

    # 5) iter_bounded_utf8_lines：跨块切分多字节 UTF-8 无损拼接；单行超限（含无换行无限流）在缓冲超标前即刻拒收
    assert MAX_SSE_LINE_BYTES == 2 * 1024 * 1024
    cjk_line = "data: 你好世界\n".encode("utf-8")
    split_resp = httpx.Response(
        200,
        stream=_ChunkedAsyncStream([cjk_line[:8], cjk_line[8:], b"data: tail"]),
    )
    lines = [line async for line in iter_bounded_utf8_lines(split_resp, max_line_bytes=64)]
    assert lines == ["data: 你好世界\n", "data: tail"]

    exact_resp = httpx.Response(200, stream=_ChunkedAsyncStream([b"a" * 15 + b"\n"]))
    assert [line async for line in iter_bounded_utf8_lines(exact_resp, max_line_bytes=16)] == ["a" * 15 + "\n"]

    over_resp = httpx.Response(200, stream=_ChunkedAsyncStream([b"a" * 16 + b"\n"]))
    with pytest.raises(ValueError, match="SSE 单行长度超过上限"):
        _ = [line async for line in iter_bounded_utf8_lines(over_resp, max_line_bytes=16)]

    # 无限无换行攻击流：在消费到少量分块即刻抛错，绝不拉爆内存
    yielded_chunks = 0

    # 模拟持续吐出无换行大块的恶意流
    class _EndlessNoNewlineStream(httpx.AsyncByteStream):
        # 每次吐出 32 字节无换行数据并累加计数
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal yielded_chunks
            for _ in range(1000):
                yielded_chunks += 1
                yield b"x" * 32

        # 关闭流
        async def aclose(self) -> None:
            return None

    oom_resp = httpx.Response(200, stream=_EndlessNoNewlineStream())
    with pytest.raises(ValueError, match="SSE 单行长度超过上限"):
        _ = [line async for line in iter_bounded_utf8_lines(oom_resp, max_line_bytes=100)]
    assert yielded_chunks <= 5

    # 6) 真实回环慢滴水服务端：全链路总截止时间准确截断；取消流读即时传播 CancelledError
    orig_is_public = net_http.is_public_ip
    monkeypatch.setattr(
        net_http,
        "is_public_ip",
        lambda ip_obj, *, is_literal_ip=False, allow_fake_ip=False: (
            True if str(ip_obj) == "127.0.0.1" else orig_is_public(ip_obj, is_literal_ip=is_literal_ip, allow_fake_ip=allow_fake_ip)
        ),
    )

    drip_started = asyncio.Event()

    # 模拟发送响应头后每 40ms 慢滴 1 字节的慢速服务端
    async def _handle_drip(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 500\r\n\r\n")
            await writer.drain()
            drip_started.set()
            for _ in range(100):
                await asyncio.sleep(0.04)
                writer.write(b"d")
                await writer.drain()
        except (OSError, ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    drip_server = await asyncio.start_server(_handle_drip, "127.0.0.1", 0)
    drip_port = drip_server.sockets[0].getsockname()[1]
    loop_dns = _make_async_dns({"drip.example": ["127.0.0.1"]})
    try:
        async with AsyncSafeHttpClient(resolve_dns=loop_dns) as client:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                await client.get(f"http://drip.example:{drip_port}/slow", timeout=0.18)
            assert time.monotonic() - t0 < 1.0

            drip_started.clear()
            t1 = time.monotonic()
            task = asyncio.create_task(client.get(f"http://drip.example:{drip_port}/cancel", timeout=10.0))
            await asyncio.wait_for(drip_started.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert time.monotonic() - t1 < 1.0
    finally:
        drip_server.close()
        await drip_server.wait_closed()
