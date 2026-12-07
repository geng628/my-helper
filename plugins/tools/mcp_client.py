"""零新增第三方依赖的 MCP (Model Context Protocol) JSON-RPC 2.0 外部工具客户端底座：支持 stdio 与 Streamable HTTP 传输。"""
from __future__ import annotations

import http.client
import inspect
import json
import logging
import math
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import quote, urlparse, urlsplit

from personal_assistant.agent.tools import (
    Tool,
    ToolExecutionResult,
    ToolRegistry,
    ToolsetProvider,
    build_tool,
)
from personal_assistant.ai.protocol import AbortSignal
from personal_assistant.ai.providers.http import redact_error_tokens
from personal_assistant.shared.files_policy import open_safe_regular_file
from personal_assistant.shared.net_http import (
    DnsResolver,
    FetchAbortedError,
    abort_http_connection,
    connect_pinned,
    encode_request_target,
    read_body_with_deadline,
    refresh_socket_timeout,
    resolve_and_validate_public_url,
)
from personal_assistant.shared.output_truncation import truncate_or_offload
from personal_assistant.shared.primitives import normalize_unfollowed_path

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-03-26"
MAX_MCP_CONFIG_BYTES = 256 * 1024
MAX_JSONRPC_LINE_BYTES = 2 * 1024 * 1024
MAX_HTTP_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_STDERR_TAIL_BYTES = 2048
MAX_TOOLS_LIST_PAGES = 20
MAX_TOOLS_PER_SERVER = 200
DEFAULT_MCP_TIMEOUT = 30.0
MAX_MCP_TIMEOUT = 120.0
DEFAULT_MCP_MAX_OUTPUT_BYTES = 16384
MIN_MCP_MAX_OUTPUT_BYTES = 256
MAX_MCP_MAX_OUTPUT_BYTES = 262_144

_SERVER_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,23}$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FORBIDDEN_CTL_RE = re.compile(r"[\x00\r\n]")
_SENSITIVE_KEY_TOKENS = ("token", "secret", "key", "auth", "pass", "cookie", "credential")
_SENSITIVE_VALUE_MIN_LEN = 4
_DEFAULT_SAFE_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"


# 校验单个配置项为有效正有限浮点数（严格拒绝 bool、NaN、Inf 与越界值）
def _require_timeout(raw: object, default: float = DEFAULT_MCP_TIMEOUT) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"timeout 必须是数字，收到：{raw!r}")
    val = float(raw)
    if not math.isfinite(val) or not (0.0 < val <= MAX_MCP_TIMEOUT):
        raise ValueError(f"timeout 必须在 (0, {MAX_MCP_TIMEOUT:g}] 秒之间，收到：{raw!r}")
    return val


# 校验单个输出字节上限参数落在安全范围内
def _require_max_output_bytes(raw: object) -> int:
    if raw is None:
        return DEFAULT_MCP_MAX_OUTPUT_BYTES
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"max_output_bytes 必须是整数，收到：{raw!r}")
    if raw < MIN_MCP_MAX_OUTPUT_BYTES or raw > MAX_MCP_MAX_OUTPUT_BYTES:
        raise ValueError(
            f"max_output_bytes 必须在 {MIN_MCP_MAX_OUTPUT_BYTES}..{MAX_MCP_MAX_OUTPUT_BYTES} 之间。"
        )
    return raw


# 校验 MCP 服务器标识名（仅允许小写字母开头、无双下划线、长度 <= 24，防命名空间歧义）
def validate_server_name(name: object) -> str:
    if not isinstance(name, str) or not _SERVER_NAME_RE.fullmatch(name) or "__" in name:
        raise ValueError(
            f"MCP 服务器名称不合法：{name!r}（仅允许小写字母开头的字母/数字/-/_，长度 <= 24 且不得含 '__'）。"
        )
    return name


# 校验外部 MCP 工具名（仅允许字母开头、无双下划线、长度 <= 32，确保跨厂商 Function Calling 兼容）
def validate_mcp_tool_name(name: object) -> str:
    if not isinstance(name, str) or not _TOOL_NAME_RE.fullmatch(name) or "__" in name:
        raise ValueError(
            f"MCP 工具名称不合法：{name!r}（仅允许字母开头的字母/数字/-/_，长度 <= 32 且不得含 '__'）。"
        )
    return name


# 脱敏 MCP 错误日志与工具输出中的通用令牌形态及已配置密钥（含 URL 编码形态）
def redact_mcp_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    masked = redact_error_tokens(text)
    for secret in secrets:
        clean = secret.strip()
        if len(clean) < _SENSITIVE_VALUE_MIN_LEN:
            continue
        masked = masked.replace(clean, "***")
        encoded = quote(clean, safe="")
        if encoded and encoded != clean:
            masked = masked.replace(encoded, "***")
    return masked


# 判断环境变量或 HTTP 请求头键名是否属于敏感凭据字段
def _is_sensitive_key(key: str) -> bool:
    lower = key.lower()
    return any(tok in lower for tok in _SENSITIVE_KEY_TOKENS)


# 展开字符串中的 ${ENV_VAR} 占位符；缺少环境变量时 fail-closed 报错，同时收集展开后的敏感凭据供全链路脱敏
def _expand_env_template(
    raw_value: str,
    *,
    env: Mapping[str, str],
    key_name: str,
    secrets_out: list[str],
) -> str:
    expanded_any = False

    # 将单个 ${VAR} 占位符替换为真实环境变量值
    def _replace(match: re.Match[str]) -> str:
        nonlocal expanded_any
        var_name = match.group(1)
        val = env.get(var_name, "")
        if not val:
            raise ValueError(f"MCP 配置字段 {key_name!r} 引用的环境变量 {var_name!r} 未设置或为空。")
        expanded_any = True
        if len(val) >= _SENSITIVE_VALUE_MIN_LEN:
            secrets_out.append(val)
        return val

    result = _ENV_PLACEHOLDER_RE.sub(_replace, raw_value)
    if _FORBIDDEN_CTL_RE.search(result):
        raise ValueError(f"MCP 配置字段 {key_name!r} 展开后不能包含换行或 NUL 控制字符。")
    if _is_sensitive_key(key_name) and len(result.strip()) >= _SENSITIVE_VALUE_MIN_LEN:
        secrets_out.append(result.strip())
        # 同时记录 Bearer <token> 里的裸令牌部分，防止远端只回显 token 本体
        if result.lower().startswith("bearer "):
            bare = result[7:].strip()
            if len(bare) >= _SENSITIVE_VALUE_MIN_LEN:
                secrets_out.append(bare)
    elif expanded_any and len(result.strip()) >= _SENSITIVE_VALUE_MIN_LEN:
        secrets_out.append(result.strip())
    return result


# 校验并解析 HTTP MCP 端点 URL：默认严格执行防 SSRF 公网校验，仅在显式 allow_private_network=True 时放行私网/回环地址
def resolve_mcp_http_url(
    url: str,
    *,
    allow_private_network: bool = False,
    allow_fake_ip: bool = False,
    resolve_dns: DnsResolver = socket.getaddrinfo,
) -> tuple[str, str, int, str]:
    if not allow_private_network:
        return resolve_and_validate_public_url(
            url,
            resolve_dns=resolve_dns,
            allow_fake_ip=allow_fake_ip,
        )
    clean = (url or "").strip()
    if not clean or _FORBIDDEN_CTL_RE.search(clean):
        raise ValueError("MCP HTTP URL 不能为空且不能包含换行或 NUL。")
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"MCP HTTP 仅允许 http 或 https 协议，已拒绝：{parsed.scheme or '空协议'}")
    host = unicodedata.normalize("NFKC", (parsed.hostname or "").strip()).lower()
    if not host:
        raise ValueError("MCP HTTP URL 缺少有效主机名。")
    try:
        raw_port = parsed.port
    except ValueError as exc:
        raise ValueError(f"MCP HTTP URL 端口无效：{exc}") from exc
    if raw_port is not None and raw_port <= 0:
        raise ValueError(f"MCP HTTP URL 端口必须为正整数：{raw_port}")
    port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)
    try:
        infos = resolve_dns(host, port)
    except OSError as exc:
        raise ValueError(f"MCP HTTP 域名解析失败（{host}）：{exc}") from exc
    for info in infos:
        sockaddr = info[4]
        if isinstance(sockaddr, tuple) and sockaddr:
            pinned_ip = str(sockaddr[0]).split("%", 1)[0]
            return clean, host, port, pinned_ip
    raise ValueError(f"MCP HTTP 未能解析出有效 IP 地址：{host}")


# 单个 MCP 外部服务器配置规格（支持 stdio 与 Streamable HTTP 双传输）
@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    transport: Literal["stdio", "http"]
    enabled: bool = True
    command: tuple[str, ...] = ()
    cwd: Path | None = None
    env: tuple[tuple[str, str], ...] = ()
    url: str = ""
    headers: tuple[tuple[str, str], ...] = ()
    allow_private_network: bool = False
    allow_fake_ip: bool = False
    timeout: float = DEFAULT_MCP_TIMEOUT
    max_output_bytes: int = DEFAULT_MCP_MAX_OUTPUT_BYTES
    allowed_tools: frozenset[str] | None = None
    secret_values: tuple[str, ...] = ()


# 解析单条 MCP 服务器配置（严格 fail-closed 校验字段类型、命令/URL 合法性、环境变量展开与 SSRF 策略）
def parse_mcp_server_config(
    name: str,
    raw: object,
    *,
    env: Mapping[str, str] | None = None,
    resolve_dns: DnsResolver = socket.getaddrinfo,
) -> MCPServerConfig:
    clean_name = validate_server_name(name)
    if not isinstance(raw, Mapping):
        raise ValueError(f"MCP 服务器 {clean_name!r} 的配置必须是 JSON 对象。")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"MCP 服务器 {clean_name!r} 的 enabled 必须是布尔值。")

    transport = raw.get("transport")
    if transport not in {"stdio", "http"}:
        raise ValueError(f"MCP 服务器 {clean_name!r} 的 transport 必须是 'stdio' 或 'http'。")

    timeout = _require_timeout(raw.get("timeout"))
    max_output_bytes = _require_max_output_bytes(raw.get("max_output_bytes"))

    raw_allowed = raw.get("allowed_tools")
    allowed_tools: frozenset[str] | None = None
    if raw_allowed is not None:
        if not isinstance(raw_allowed, list) or not all(isinstance(x, str) for x in raw_allowed):
            raise ValueError(f"MCP 服务器 {clean_name!r} 的 allowed_tools 必须是工具名字符串数组。")
        allowed_tools = frozenset(validate_mcp_tool_name(item) for item in raw_allowed)

    source_env = os.environ if env is None else env
    secrets_list: list[str] = []

    if transport == "stdio":
        raw_cmd = raw.get("command")
        if not isinstance(raw_cmd, list) or not raw_cmd or not all(isinstance(x, str) and x.strip() for x in raw_cmd):
            raise ValueError(f"MCP stdio 服务器 {clean_name!r} 的 command 必须是非空字符串数组。")
        if any(_FORBIDDEN_CTL_RE.search(part) for part in raw_cmd):
            raise ValueError(f"MCP stdio 服务器 {clean_name!r} 的 command 不能包含换行或 NUL。")
        raw_cwd = raw.get("cwd")
        cwd_path: Path | None = None
        if raw_cwd is not None and str(raw_cwd).strip():
            if not isinstance(raw_cwd, str) or _FORBIDDEN_CTL_RE.search(raw_cwd):
                raise ValueError(f"MCP stdio 服务器 {clean_name!r} 的 cwd 不合法。")
            cand_cwd = normalize_unfollowed_path(raw_cwd.strip())
            if cand_cwd.is_symlink() or not cand_cwd.is_dir():
                raise ValueError(f"MCP stdio 服务器 {clean_name!r} 的 cwd 必须是已存在的非软链目录。")
            cwd_path = cand_cwd

        raw_env = raw.get("env") or {}
        if not isinstance(raw_env, Mapping):
            raise ValueError(f"MCP stdio 服务器 {clean_name!r} 的 env 必须是 JSON 对象。")
        env_pairs: list[tuple[str, str]] = []
        for k, v in raw_env.items():
            if not isinstance(k, str) or not k.strip() or _FORBIDDEN_CTL_RE.search(k) or "=" in k:
                raise ValueError(f"MCP stdio 服务器 {clean_name!r} 包含非法环境变量名：{k!r}")
            if not isinstance(v, str):
                raise ValueError(f"MCP stdio 服务器 {clean_name!r} 的环境变量 {k!r} 值必须是字符串。")
            expanded = _expand_env_template(v, env=source_env, key_name=k, secrets_out=secrets_list)
            env_pairs.append((k, expanded))

        return MCPServerConfig(
            name=clean_name,
            transport="stdio",
            enabled=enabled,
            command=tuple(raw_cmd),
            cwd=cwd_path,
            env=tuple(env_pairs),
            timeout=timeout,
            max_output_bytes=max_output_bytes,
            allowed_tools=allowed_tools,
            secret_values=tuple(dict.fromkeys(secrets_list)),
        )

    # HTTP 传输分支：校验 allow_private_network、请求头与 URL（默认严格防 SSRF）
    allow_private = raw.get("allow_private_network", False)
    if not isinstance(allow_private, bool):
        raise ValueError(f"MCP HTTP 服务器 {clean_name!r} 的 allow_private_network 必须是布尔值。")
    allow_fake_ip = raw.get("allow_fake_ip", False)
    if not isinstance(allow_fake_ip, bool):
        raise ValueError(f"MCP HTTP 服务器 {clean_name!r} 的 allow_fake_ip 必须是布尔值。")

    raw_url = raw.get("url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError(f"MCP HTTP 服务器 {clean_name!r} 缺少有效 url。")
    if enabled:
        clean_url, _, _, _ = resolve_mcp_http_url(
            raw_url,
            allow_private_network=allow_private,
            allow_fake_ip=allow_fake_ip,
            resolve_dns=resolve_dns,
        )
    else:
        clean_url = raw_url.strip()

    raw_headers = raw.get("headers") or {}
    if not isinstance(raw_headers, Mapping):
        raise ValueError(f"MCP HTTP 服务器 {clean_name!r} 的 headers 必须是 JSON 对象。")
    header_pairs: list[tuple[str, str]] = []
    for hk, hv in raw_headers.items():
        if (
            not isinstance(hk, str)
            or not hk.strip()
            or _FORBIDDEN_CTL_RE.search(hk)
            or ":" in hk
            or any(ch.isspace() for ch in hk)
        ):
            raise ValueError(f"MCP HTTP 服务器 {clean_name!r} 包含非法请求头名称：{hk!r}")
        if not isinstance(hv, str):
            raise ValueError(f"MCP HTTP 服务器 {clean_name!r} 的请求头 {hk!r} 值必须是字符串。")
        expanded = _expand_env_template(hv, env=source_env, key_name=hk, secrets_out=secrets_list)
        header_pairs.append((hk, expanded))

    return MCPServerConfig(
        name=clean_name,
        transport="http",
        enabled=enabled,
        url=clean_url,
        headers=tuple(header_pairs),
        allow_private_network=allow_private,
        allow_fake_ip=allow_fake_ip,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
        allowed_tools=allowed_tools,
        secret_values=tuple(dict.fromkeys(secrets_list)),
    )


# 读取并严格解析 data/config/mcp.json（文件不存在返回空元组；软链、畸形 JSON 或非法配置严格 fail-closed 抛 ValueError）
def load_mcp_config(
    config_path: Path | str,
    *,
    env: Mapping[str, str] | None = None,
    resolve_dns: DnsResolver = socket.getaddrinfo,
) -> tuple[MCPServerConfig, ...]:
    target = normalize_unfollowed_path(config_path)
    if not target.exists() and not target.is_symlink():
        return ()
    stream, _ = open_safe_regular_file(
        target,
        max_bytes=MAX_MCP_CONFIG_BYTES,
        allow_empty=False,
        label=target.name,
    )
    with stream:
        raw_bytes = stream.read(MAX_MCP_CONFIG_BYTES + 1)
    if len(raw_bytes) > MAX_MCP_CONFIG_BYTES:
        raise ValueError(f"MCP 配置文件体积超过上限（最大 {MAX_MCP_CONFIG_BYTES} 字节）。")
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"MCP 配置文件不是合法 UTF-8 JSON：{redact_error_tokens(str(exc))}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("MCP 配置文件顶层必须是 JSON 对象。")
    raw_servers = parsed.get("servers", {})
    if not isinstance(raw_servers, dict):
        raise ValueError("MCP 配置的 servers 字段必须是 JSON 对象。")
    servers: list[MCPServerConfig] = []
    for srv_name, srv_raw in raw_servers.items():
        servers.append(
            parse_mcp_server_config(
                str(srv_name),
                srv_raw,
                env=env,
                resolve_dns=resolve_dns,
            )
        )
    return tuple(servers)


# MCP 传输客户端最小结构协议（stdio 与 Streamable HTTP 共享同一调用契约）
class MCPTransportClient(Protocol):
    config: MCPServerConfig

    # 发起 MCP JSON-RPC 2.0 双向请求并等待匹配 id 的结果对象
    def request(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]: ...

    # 发送 MCP JSON-RPC 2.0 单向通知（无需响应 id）
    def notify(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
    ) -> None: ...

    # 幂等关闭底层传输与进程资源
    def close(self) -> None: ...


# 从 JSON-RPC 响应字典提取 result 或将 error 对象转化为清晰中文异常
def _extract_jsonrpc_result(resp: Mapping[str, object], *, method: str, secrets: tuple[str, ...]) -> dict[str, object]:
    if "error" in resp and resp["error"] is not None:
        err = resp["error"]
        if isinstance(err, Mapping):
            code = err.get("code", "")
            msg = redact_mcp_text(str(err.get("message") or "未知错误"), secrets)
            raise RuntimeError(f"MCP {method} 返回错误（code={code}）：{msg}")
        raise RuntimeError(f"MCP {method} 返回错误：{redact_mcp_text(str(err), secrets)}")
    result = resp.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"MCP {method} 响应缺少合法 result 对象。")
    return result


# 为 stdio MCP 子进程构造最小安全环境变量（绝不泄漏宿主 API Key 或 Bot Token）
def _build_stdio_env(cfg: MCPServerConfig) -> dict[str, str]:
    base_env: dict[str, str] = {
        "PATH": os.environ.get("PATH") or _DEFAULT_SAFE_PATH,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(cfg.cwd) if cfg.cwd is not None else tempfile.gettempdir(),
        "TMPDIR": tempfile.gettempdir(),
    }
    for k, v in cfg.env:
        base_env[k] = v
    return base_env


# stdio 传输 MCP 客户端：独立进程组运行、有界行读取、后台 stderr 排空、支持 timeout/abort_signal 并在 close() 按整组回收
class MCPStdioClient:
    # 启动独立进程组 MCP 子进程并拉起有界 stdout/stderr 后台读取线程
    def __init__(self, config: MCPServerConfig) -> None:
        if config.transport != "stdio":
            raise ValueError("MCPStdioClient 仅支持 transport='stdio' 配置。")
        self.config = config
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id = 0
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._stderr_tail: deque[str] = deque(maxlen=32)
        self._closed = False
        self._fatal_error: str | None = None

        self._proc = subprocess.Popen(
            list(config.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            start_new_session=True,
            cwd=str(config.cwd) if config.cwd is not None else None,
            env=_build_stdio_env(config),
        )
        # start_new_session=True 下子进程即为新进程组组长，提前锁存 pgid 确保父进程退出后仍能精准回收孙进程
        self._pgid = self._proc.pid
        self._stdout_thread = threading.Thread(
            target=self._stdout_loop,
            name=f"mcp-stdio-out-{config.name}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            name=f"mcp-stdio-err-{config.name}",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    # 后台有界排空子进程 stderr，防止管道缓冲区满引发死锁，同时留存脱敏尾段供排障
    def _stderr_loop(self) -> None:
        stream = self._proc.stderr
        if stream is None:
            return
        total_kept = 0
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                text = redact_mcp_text(chunk.decode("utf-8", errors="replace"), self.config.secret_values).strip()
                if not text:
                    continue
                if total_kept > MAX_STDERR_TAIL_BYTES and self._stderr_tail:
                    self._stderr_tail.popleft()
                snippet = text[-512:]
                self._stderr_tail.append(snippet)
                total_kept += len(snippet)
        except OSError:
            pass

    # 汇总当前已收集的脱敏 stderr 尾段摘要
    def _stderr_summary(self) -> str:
        tail = " | ".join(self._stderr_tail).strip()
        return tail[-300:] if tail else ""

    # 唤醒全部在途等待者并广播连接中断原因
    def _fail_all_pending(self, reason: str) -> None:
        with self._lock:
            if self._fatal_error is None:
                self._fatal_error = reason
            waiters = list(self._pending.values())
            self._pending.clear()
        for ev, box in waiters:
            box["error"] = reason
            ev.set()

    # 后台按行有界读取子进程 stdout JSON-RPC 帧并分发到对应请求等待者
    def _stdout_loop(self) -> None:
        stream = self._proc.stdout
        if stream is None:
            self._fail_all_pending("MCP 子进程缺少 stdout 管道。")
            return
        try:
            while True:
                raw_line = stream.readline(MAX_JSONRPC_LINE_BYTES + 1)
                if not raw_line:
                    break
                if len(raw_line) > MAX_JSONRPC_LINE_BYTES:
                    self._fail_all_pending(
                        f"MCP 服务器单行响应超过安全上限（>{MAX_JSONRPC_LINE_BYTES} 字节），已断开。"
                    )
                    self._terminate_process_group()
                    return
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict) or "id" not in payload:
                    continue
                req_id = payload.get("id")
                if not isinstance(req_id, int):
                    continue
                with self._lock:
                    waiter = self._pending.pop(req_id, None)
                if waiter is not None:
                    ev, box = waiter
                    box["response"] = payload
                    ev.set()
        except OSError as exc:
            self._fail_all_pending(f"MCP stdout 读取失败：{redact_mcp_text(str(exc), self.config.secret_values)}")
            return
        rc = self._proc.poll()
        stderr_hint = self._stderr_summary()
        detail = f"（stderr: {stderr_hint}）" if stderr_hint else ""
        self._fail_all_pending(f"MCP 子进程已退出（returncode={rc}）{detail}")

    # 串行向子进程 stdin 写入单行 JSON-RPC 帧并立即 flush
    def _write_message(self, payload: dict[str, object]) -> None:
        line = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            stdin = self._proc.stdin
            if self._closed or stdin is None or stdin.closed:
                raise RuntimeError("MCP stdio 客户端已关闭。")
            try:
                stdin.write(line)
                stdin.flush()
            except OSError as exc:
                raise RuntimeError(
                    f"向 MCP 子进程发送请求失败：{redact_mcp_text(str(exc), self.config.secret_values)}"
                ) from exc

    # 发送 JSON-RPC 2.0 通知帧（无 id，不阻塞等待响应）
    def notify(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        del timeout
        msg: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write_message(msg)

    # 发送 JSON-RPC 2.0 请求并等待响应，严格支持 per-call timeout 与 abort_signal 即时取消
    def request(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        if abort_signal is not None and abort_signal.aborted:
            raise FetchAbortedError(abort_signal.reason or "MCP 请求已取消")
        eff_timeout = self.config.timeout if timeout is None else _require_timeout(timeout)

        ev = threading.Event()
        box: dict[str, Any] = {}
        with self._lock:
            if self._closed:
                raise RuntimeError("MCP stdio 客户端已关闭。")
            if self._fatal_error is not None:
                raise RuntimeError(self._fatal_error)
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = (ev, box)

        unsub = abort_signal.subscribe(ev.set) if abort_signal is not None else None
        try:
            payload: dict[str, object] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._write_message(payload)
            if abort_signal is not None and abort_signal.aborted:
                raise FetchAbortedError(abort_signal.reason or "MCP 请求已取消")
            signaled = ev.wait(timeout=eff_timeout)
            if abort_signal is not None and abort_signal.aborted:
                raise FetchAbortedError(abort_signal.reason or "MCP 请求已取消")
            if not signaled:
                raise TimeoutError(f"MCP 请求 {method} 超时（>{eff_timeout:g}s）。")
            if "error" in box:
                raise RuntimeError(str(box["error"]))
            resp = box.get("response")
            if not isinstance(resp, dict):
                raise RuntimeError(f"MCP 请求 {method} 未收到合法响应。")
            return _extract_jsonrpc_result(resp, method=method, secrets=self.config.secret_values)
        finally:
            if unsub is not None:
                unsub()
            with self._lock:
                self._pending.pop(req_id, None)

    # 探测当前独立进程组是否仍有存活成员（父进程或衍生孙进程）
    @staticmethod
    def _pgrp_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    # 向整个独立 POSIX 进程组发送信号（兼容组长已退出但孙进程仍驻留的孤儿场景）
    def _signal_process_group(self, sig: signal.Signals) -> None:
        try:
            os.killpg(self._pgid, sig)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
        if self._proc.poll() is None:
            try:
                if sig == signal.SIGKILL:
                    self._proc.kill()
                else:
                    self._proc.terminate()
            except OSError:
                pass

    # 按独立 POSIX 进程组 SIGTERM -> SIGKILL 彻底回收子进程及其衍生孙进程（即使组长已先行退出）
    def _terminate_process_group(self, *, grace_seconds: float = 0.4) -> None:
        proc = self._proc
        pgid = self._pgid
        self._signal_process_group(signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            exited = proc.poll() is not None
            if exited and not self._pgrp_alive(pgid):
                return
            time.sleep(0.02)

        if proc.poll() is None or self._pgrp_alive(pgid):
            self._signal_process_group(signal.SIGKILL)
        if proc.poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        kill_deadline = time.monotonic() + 0.5
        while time.monotonic() < kill_deadline and self._pgrp_alive(pgid):
            time.sleep(0.02)

    # 幂等关闭 stdio 客户端：先关 stdin 邀请优雅退场，再全组回收残留父/孙进程，最后先 join 线程再安全关闭管道防锁死
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._fail_all_pending("MCP stdio 客户端已关闭。")
        with self._write_lock:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass

        grace_deadline = time.monotonic() + 0.25
        while time.monotonic() < grace_deadline:
            if self._proc.poll() is not None:
                break
            time.sleep(0.02)

        # 无论组长是超时未退还是已退但留有孙进程，统一按整组彻底回收，防止孤儿进程占住 stdout/stderr
        if self._proc.poll() is None or self._pgrp_alive(self._pgid):
            self._terminate_process_group()

        self._stdout_thread.join(timeout=1.0)
        self._stderr_thread.join(timeout=1.0)
        for pipe, reader_thread in (
            (self._proc.stdout, self._stdout_thread),
            (self._proc.stderr, self._stderr_thread),
        ):
            if pipe is not None and not pipe.closed and not reader_thread.is_alive():
                try:
                    pipe.close()
                except OSError:
                    pass


# 从 text/event-stream (SSE) 响应体解析匹配指定 request_id 的 JSON-RPC 2.0 响应字典
def parse_sse_jsonrpc_response(raw_text: str, *, request_id: int) -> dict[str, object]:
    data_lines: list[str] = []
    fallback: dict[str, object] | None = None

    # 解析当前累积的 SSE 事件 data 负载并尝试匹配目标 request_id
    def _flush() -> dict[str, object] | None:
        nonlocal fallback
        if not data_lines:
            return None
        joined = "\n".join(data_lines).strip()
        data_lines.clear()
        if not joined or joined == "[DONE]":
            return None
        try:
            obj = json.loads(joined)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        if obj.get("id") == request_id:
            return obj
        if "result" in obj or "error" in obj:
            fallback = obj
        return None

    for raw_line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not raw_line.strip():
            matched = _flush()
            if matched is not None:
                return matched
            continue
        if raw_line.startswith(":"):
            continue
        if raw_line.startswith("data:"):
            data_lines.append(raw_line[5:].lstrip(" "))
    matched = _flush()
    if matched is not None:
        return matched
    if fallback is not None:
        return fallback
    raise RuntimeError(f"MCP SSE 响应中未找到 id={request_id} 的 JSON-RPC 结果帧。")


# Streamable HTTP 传输 MCP 客户端：支持 DNS Pinning SSRF 防护、JSON 与 SSE 双响应格式、Mcp-Session-Id 与协同取消
class MCPHttpClient:
    # 初始化 Streamable HTTP MCP 客户端配置与可选 DNS 解析/TLS 上下文注入点
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        resolve_dns: DnsResolver = socket.getaddrinfo,
        ssl_context: Any = None,
    ) -> None:
        if config.transport != "http":
            raise ValueError("MCPHttpClient 仅支持 transport='http' 配置。")
        self.config = config
        self._resolve_dns = resolve_dns
        self._ssl_context = ssl_context
        self._lock = threading.Lock()
        self._next_id = 0
        self._session_id: str | None = None
        self._closed = False

    # 向已校验钉住 IP 的 MCP 端点发起单次 JSON-RPC POST 请求，拒绝重定向并同时兼容 JSON 与 SSE 响应
    def _post_jsonrpc(
        self,
        payload: dict[str, object],
        *,
        request_id: int | None,
        timeout: float,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object] | None:
        if self._closed:
            raise RuntimeError("MCP HTTP 客户端已关闭。")
        if abort_signal is not None and abort_signal.aborted:
            raise FetchAbortedError(abort_signal.reason or "MCP HTTP 请求已取消")

        deadline = time.monotonic() + timeout
        clean_url, host, port, pinned_ip = resolve_mcp_http_url(
            self.config.url,
            allow_private_network=self.config.allow_private_network,
            allow_fake_ip=self.config.allow_fake_ip,
            resolve_dns=self._resolve_dns,
        )
        parts = urlsplit(clean_url)
        target_path = encode_request_target(parts.path, parts.query)
        req_headers: dict[str, str] = {
            "User-Agent": "my-helper-mcp/0.1",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        for hk, hv in self.config.headers:
            req_headers[hk] = hv
        with self._lock:
            if self._session_id:
                req_headers["Mcp-Session-Id"] = self._session_id

        step_timeout = max(0.001, deadline - time.monotonic())
        conn = connect_pinned(
            parts.scheme.lower(),
            host,
            port,
            pinned_ip,
            step_timeout,
            ssl_context=self._ssl_context,
        )
        raw_sock = conn.sock
        unsub = (
            abort_signal.subscribe(lambda s=raw_sock, c=conn: abort_http_connection(s, c))
            if abort_signal is not None
            else None
        )
        resp: http.client.HTTPResponse | None = None
        try:
            if abort_signal is not None and abort_signal.aborted:
                raise FetchAbortedError(abort_signal.reason or "MCP HTTP 请求已取消")
            refresh_socket_timeout(raw_sock, deadline, "MCP HTTP 请求超时。")
            body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request("POST", target_path, body=body_bytes, headers=req_headers)
            refresh_socket_timeout(raw_sock, deadline, "MCP HTTP 请求超时。")
            resp = conn.getresponse()
            if abort_signal is not None and abort_signal.aborted:
                raise FetchAbortedError(abort_signal.reason or "MCP HTTP 请求已取消")

            session_hdr = (resp.getheader("Mcp-Session-Id") or "").strip()
            if session_hdr:
                with self._lock:
                    self._session_id = session_hdr

            if 300 <= resp.status < 400:
                raise RuntimeError(f"MCP HTTP 拒绝不安全的重定向响应（HTTP {resp.status}）。")
            if resp.status >= 400:
                err_raw = read_body_with_deadline(
                    resp,
                    4096,
                    deadline,
                    sock=conn.sock or raw_sock,
                    abort_signal=abort_signal,
                )
                err_snippet = redact_mcp_text(
                    err_raw.decode("utf-8", errors="replace").strip()[:300],
                    self.config.secret_values,
                )
                raise RuntimeError(
                    f"MCP HTTP 请求失败（HTTP {resp.status} {resp.reason}）"
                    + (f"：{err_snippet}" if err_snippet else "")
                )

            if request_id is None and resp.status in {200, 202, 204}:
                return None

            raw_body = read_body_with_deadline(
                resp,
                MAX_HTTP_RESPONSE_BYTES,
                deadline,
                sock=conn.sock or raw_sock,
                abort_signal=abort_signal,
            )
            if len(raw_body) > MAX_HTTP_RESPONSE_BYTES:
                raise RuntimeError(f"MCP HTTP 响应超过大小上限（>{MAX_HTTP_RESPONSE_BYTES} 字节）。")
            ctype = (resp.getheader("Content-Type") or "application/json").split(";", 1)[0].strip().lower()
            text = raw_body.decode("utf-8", errors="replace")
            if ctype == "text/event-stream":
                assert request_id is not None
                return parse_sse_jsonrpc_response(text, request_id=request_id)
            if ctype == "application/json" or not ctype:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"MCP HTTP JSON 响应解析失败：{exc}") from exc
                if not isinstance(parsed, dict):
                    raise RuntimeError("MCP HTTP 响应顶层必须是 JSON 对象。")
                return parsed
            raise RuntimeError(f"MCP HTTP 返回不支持的内容类型：{ctype}")
        except FetchAbortedError:
            raise
        except Exception:
            if abort_signal is not None and abort_signal.aborted:
                raise FetchAbortedError(abort_signal.reason or "MCP HTTP 请求已取消") from None
            raise
        finally:
            if unsub is not None:
                unsub()
            if resp is not None:
                resp.close()
            conn.close()

    # 发送 Streamable HTTP JSON-RPC 2.0 通知
    def notify(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        eff_timeout = self.config.timeout if timeout is None else _require_timeout(timeout)
        payload: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._post_jsonrpc(payload, request_id=None, timeout=eff_timeout)

    # 发送 Streamable HTTP JSON-RPC 2.0 请求并解析匹配 id 的响应结果
    def request(
        self,
        method: str,
        params: dict[str, object] | None = None,
        *,
        timeout: float | None = None,
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        eff_timeout = self.config.timeout if timeout is None else _require_timeout(timeout)
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
        payload: dict[str, object] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        resp = self._post_jsonrpc(
            payload,
            request_id=req_id,
            timeout=eff_timeout,
            abort_signal=abort_signal,
        )
        if not isinstance(resp, dict):
            raise RuntimeError(f"MCP HTTP {method} 未返回有效 JSON-RPC 响应。")
        return _extract_jsonrpc_result(resp, method=method, secrets=self.config.secret_values)

    # 幂等关闭 HTTP 客户端状态
    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._session_id = None


# 执行标准 MCP 握手（initialize + notifications/initialized）与分页 tools/list 发现
def handshake_and_list_tools(client: MCPTransportClient) -> list[dict[str, object]]:
    client.request(
        "initialize",
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "my-helper", "version": "0.1.0"},
        },
    )
    client.notify("notifications/initialized", {})
    tools: list[dict[str, object]] = []
    cursor: str | None = None
    for _ in range(MAX_TOOLS_LIST_PAGES):
        params: dict[str, object] = {"cursor": cursor} if cursor else {}
        result = client.request("tools/list", params)
        raw_list = result.get("tools")
        if not isinstance(raw_list, list):
            raise RuntimeError("MCP tools/list 响应缺少合法 tools 数组。")
        for entry in raw_list:
            if isinstance(entry, dict):
                tools.append(entry)
                if len(tools) >= MAX_TOOLS_PER_SERVER:
                    return tools
        next_cursor = result.get("nextCursor")
        if isinstance(next_cursor, str) and next_cursor.strip():
            cursor = next_cursor.strip()
        else:
            break
    return tools


# 将外部 MCP tools/call 返回的 content 块数组格式化为干净的纯文本正文
def format_mcp_call_result(result: Mapping[str, object]) -> tuple[str, bool]:
    is_error = bool(result.get("isError", False))
    raw_content = result.get("content")
    parts: list[str] = []
    if isinstance(raw_content, list):
        for block in raw_content:
            if not isinstance(block, Mapping):
                continue
            btype = str(block.get("type") or "")
            if btype == "text":
                text = str(block.get("text") or "")
                if text:
                    parts.append(text)
            elif btype == "image":
                mime = str(block.get("mimeType") or "image/*")
                parts.append(f"[MCP 图片内容：{mime}]")
            elif btype == "resource":
                res = block.get("resource")
                if isinstance(res, Mapping):
                    uri = str(res.get("uri") or "")
                    res_text = str(res.get("text") or "")
                    parts.append(f"[MCP 资源 {uri}]\n{res_text}".strip())
            else:
                parts.append(json.dumps(dict(block), ensure_ascii=False))
    elif raw_content is not None:
        parts.append(str(raw_content))

    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False, indent=2))
    body = "\n".join(parts).strip() or ("（MCP 工具返回空错误结果）" if is_error else "（MCP 工具执行成功，无文本输出）")
    return body, is_error


# 将 MCP JSON Schema inputSchema 映射为 Layer 2 Tool 参数签名及类型还原表
def _extract_mcp_schema(
    input_schema: object,
) -> tuple[dict[str, str], tuple[str, ...], dict[str, tuple[str, ...]], frozenset[str], dict[str, str]]:
    if not isinstance(input_schema, Mapping):
        return {}, (), {}, frozenset(), {}
    raw_props = input_schema.get("properties")
    if not isinstance(raw_props, Mapping):
        return {}, (), {}, frozenset(), {}

    params: dict[str, str] = {}
    enums: dict[str, tuple[str, ...]] = {}
    types: dict[str, str] = {}
    for pname, pschema in raw_props.items():
        if not isinstance(pname, str) or not pname.strip():
            continue
        if pname == "abort_signal":
            raise ValueError("MCP 工具参数名不能使用保留运行态字段 'abort_signal'。")
        if isinstance(pschema, Mapping):
            ptype = str(pschema.get("type") or "string").strip().lower()
            desc = str(pschema.get("description") or pname).strip() or pname
            if ptype and ptype != "string":
                desc = f"[{ptype}] {desc}"
            params[pname] = desc
            types[pname] = ptype
            raw_enum = pschema.get("enum")
            if isinstance(raw_enum, list) and raw_enum and all(isinstance(v, str) and v for v in raw_enum):
                enums[pname] = tuple(raw_enum)
        else:
            params[pname] = pname
            types[pname] = "string"

    raw_req = input_schema.get("required")
    req_set = {str(x) for x in raw_req if isinstance(x, str)} if isinstance(raw_req, list) else set()
    required = tuple(k for k in params if k in req_set)
    allow_empty = frozenset(k for k, t in types.items() if t == "string" and k not in req_set)
    return params, required, enums, allow_empty, types


# 将模型传入的标量/容器参数归一化为字符串，使 Layer 2 ToolRegistry 白名单校验兼容 MCP 布尔/数组/对象参数
def _prepare_mcp_arguments(raw: Mapping[str, object]) -> Mapping[str, object]:
    cleaned: dict[str, object] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, bool):
            cleaned[k] = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            cleaned[k] = json.dumps(v, ensure_ascii=False)
        else:
            cleaned[k] = v
    return cleaned


# 按 MCP inputSchema 声明类型将校验后的字符串参数还原为准确 JSON 值
def _coerce_mcp_arguments(values: Mapping[str, str], types: Mapping[str, str]) -> dict[str, object]:
    coerced: dict[str, object] = {}
    for k, v in values.items():
        ptype = types.get(k, "string")
        if ptype == "integer":
            try:
                coerced[k] = int(v.strip())
            except ValueError as exc:
                raise ValueError(f"参数 {k} 必须是整数，收到：{v!r}") from exc
        elif ptype == "number":
            try:
                num = float(v.strip())
            except ValueError as exc:
                raise ValueError(f"参数 {k} 必须是数字，收到：{v!r}") from exc
            if not math.isfinite(num):
                raise ValueError(f"参数 {k} 必须是有限数字。")
            coerced[k] = num
        elif ptype == "boolean":
            low = v.strip().lower()
            if low in {"true", "1"}:
                coerced[k] = True
            elif low in {"false", "0"}:
                coerced[k] = False
            else:
                raise ValueError(f"参数 {k} 必须是 true 或 false，收到：{v!r}")
        elif ptype in {"array", "object"}:
            try:
                parsed = json.loads(v)
            except json.JSONDecodeError as exc:
                raise ValueError(f"参数 {k} 必须是合法 JSON {ptype}：{exc}") from exc
            expected = list if ptype == "array" else dict
            if not isinstance(parsed, expected):
                raise ValueError(f"参数 {k} 必须是 JSON {ptype}。")
            coerced[k] = parsed
        else:
            coerced[k] = v
    return coerced


# 将单个已发现的远端 MCP 工具桥接为纯净 Layer 2 Tool（统一走 hooks、脱敏与截断，risk='network' 防同轮写规则）
def _build_bridged_mcp_tool(
    *,
    server_name: str,
    raw_tool_name: str,
    description: str,
    input_schema: object,
    client: MCPTransportClient,
    offload_dir: Path | None,
) -> Tool:
    bridged_name = f"mcp__{server_name}__{raw_tool_name}"
    params, required, enums, allow_empty, param_types = _extract_mcp_schema(input_schema)

    # 执行单次 MCP tools/call 并应用全链路密钥脱敏与输出安全截断（原生 **kwargs 兼容连字符/关键字参数，且零泄漏会话上下文）
    def _invoke(**kwargs: Any) -> ToolExecutionResult:
        raw_abort = kwargs.pop("abort_signal", None)
        abort_sig: AbortSignal | None = (
            raw_abort
            if (raw_abort is not None and hasattr(raw_abort, "aborted") and hasattr(raw_abort, "subscribe"))
            else None
        )
        declared_kwargs = {k: str(v) for k, v in kwargs.items() if k in params}
        try:
            typed_args = _coerce_mcp_arguments(declared_kwargs, param_types)
        except ValueError as exc:
            return ToolExecutionResult(content=f"错误：{exc}", is_error=True)

        secrets = client.config.secret_values
        try:
            raw_result = client.request(
                "tools/call",
                {"name": raw_tool_name, "arguments": typed_args},
                abort_signal=abort_sig,
            )
        except FetchAbortedError:
            return ToolExecutionResult(content="错误：MCP 工具调用已取消。", is_error=True)
        except TimeoutError as exc:
            return ToolExecutionResult(
                content=f"错误：{redact_mcp_text(str(exc), secrets)}",
                is_error=True,
                details={"mcp_server": server_name, "mcp_tool": raw_tool_name, "timeout": True},
            )
        except Exception as exc:  # noqa: BLE001
            detail = redact_mcp_text(f"{type(exc).__name__}: {exc}", secrets)
            return ToolExecutionResult(
                content=f"错误：MCP 工具 {server_name}/{raw_tool_name} 调用失败（{detail}）。",
                is_error=True,
                details={"mcp_server": server_name, "mcp_tool": raw_tool_name},
            )

        body, is_err = format_mcp_call_result(raw_result)
        redacted = redact_mcp_text(body, secrets)
        formatted = truncate_or_offload(
            redacted,
            client.config.max_output_bytes,
            tag=f"mcp-{server_name}-{raw_tool_name}",
            mode="head",
            offload_dir=offload_dir,
        )
        return ToolExecutionResult(
            content=formatted,
            is_error=is_err,
            details={"mcp_server": server_name, "mcp_tool": raw_tool_name},
        )

    # 签名仅声明内部上下文键 abort_signal（避免对含连字符/Python 关键字的 JSON Schema 属性名调用 inspect.Parameter 抛错，同时阻止 turn_ctx 透传）
    setattr(
        _invoke,
        "__signature__",
        inspect.Signature(
            [inspect.Parameter("abort_signal", inspect.Parameter.KEYWORD_ONLY, default=None)]
        ),
    )

    clean_desc = f"[MCP:{server_name}] {description.strip() or raw_tool_name}"
    return build_tool(
        _invoke,
        name=bridged_name,
        description=clean_desc,
        parameters=params,
        param_enums=enums or None,
        required=required,
        risk="network",
        always_on=True,
        parallel=False,
        label=f"MCP:{server_name}/{raw_tool_name}",
        prepare_arguments=_prepare_mcp_arguments,
        allow_empty_params=allow_empty,
    )


ClientFactory = Callable[[MCPServerConfig], MCPTransportClient]


# 根据配置传输类型构造默认 stdio 或 Streamable HTTP MCP 客户端
def _default_client_factory(
    cfg: MCPServerConfig,
    *,
    resolve_dns: DnsResolver = socket.getaddrinfo,
) -> MCPTransportClient:
    if cfg.transport == "stdio":
        return MCPStdioClient(cfg)
    return MCPHttpClient(cfg, resolve_dns=resolve_dns)


# 可选默认关闭的 MCP 外部工具桥接管理器（ToolsetProvider 子类）：单服故障隔离、配置严检 fail-closed、脱敏观测与整组回收
class MCPBridgeManager(ToolsetProvider):
    # 初始化空或已装配状态的 MCP 管理器（负责跟踪客户端、桥接工具、命名冲突与脱敏错误信息）
    def __init__(
        self,
        *,
        configured: bool = False,
        offload_dir: Path | None = None,
    ) -> None:
        self.configured = configured
        self._offload_dir = offload_dir
        self._clients: dict[str, MCPTransportClient] = {}
        self._tools: list[Tool] = []
        self._config_error: str = ""
        self._server_errors: dict[str, str] = {}
        self._closed = False

    # 从 data/config/mcp.json 加载并连接全部启用服务器：文件不存在零开销空操作，单服启动失败隔离不拖垮助手
    @classmethod
    def from_config_file(
        cls,
        config_path: Path | str,
        *,
        offload_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        resolve_dns: DnsResolver = socket.getaddrinfo,
        client_factory: ClientFactory | None = None,
    ) -> "MCPBridgeManager":
        target = normalize_unfollowed_path(config_path)
        if not target.exists() and not target.is_symlink():
            return cls(configured=False, offload_dir=offload_dir)

        manager = cls(configured=True, offload_dir=offload_dir)
        try:
            stream, _ = open_safe_regular_file(
                target,
                max_bytes=MAX_MCP_CONFIG_BYTES,
                allow_empty=False,
                label=target.name,
            )
            with stream:
                raw_bytes = stream.read(MAX_MCP_CONFIG_BYTES + 1)
            if len(raw_bytes) > MAX_MCP_CONFIG_BYTES:
                raise ValueError(f"MCP 配置文件体积超过上限（最大 {MAX_MCP_CONFIG_BYTES} 字节）。")
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("MCP 配置文件顶层必须是 JSON 对象。")
            raw_servers = parsed.get("servers", {})
            if not isinstance(raw_servers, dict):
                raise ValueError("MCP 配置的 servers 字段必须是 JSON 对象。")
        except Exception as exc:  # noqa: BLE001
            err_msg = redact_error_tokens(f"{type(exc).__name__}: {exc}")
            manager._config_error = err_msg
            logger.warning("MCP 配置文件加载失败（fail-closed，已跳过全部 MCP 工具）：%s", err_msg)
            return manager

        if not raw_servers:
            manager.configured = False
            return manager

        factory = client_factory or (lambda cfg: _default_client_factory(cfg, resolve_dns=resolve_dns))
        seen_bridged: set[str] = set()

        for raw_srv_name, raw_srv_cfg in raw_servers.items():
            srv_key = str(raw_srv_name)
            try:
                cfg = parse_mcp_server_config(
                    srv_key,
                    raw_srv_cfg,
                    env=env,
                    resolve_dns=resolve_dns,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = redact_error_tokens(str(exc))
                manager._server_errors[srv_key] = err_msg
                logger.warning("MCP 服务器 %r 配置校验失败（已拦截）：%s", srv_key, err_msg)
                continue

            if not cfg.enabled:
                continue

            client: MCPTransportClient | None = None
            try:
                client = factory(cfg)
                discovered = handshake_and_list_tools(client)
                server_tools: list[Tool] = []
                tool_rejections: list[str] = []
                for entry in discovered:
                    raw_tname = entry.get("name")
                    try:
                        valid_tname = validate_mcp_tool_name(raw_tname)
                    except ValueError as exc:
                        tool_rejections.append(str(exc))
                        continue
                    if cfg.allowed_tools is not None and valid_tname not in cfg.allowed_tools:
                        continue
                    bridged_name = f"mcp__{cfg.name}__{valid_tname}"
                    if bridged_name in seen_bridged:
                        tool_rejections.append(f"工具名冲突（已拒绝重复注册）：{bridged_name}")
                        continue
                    try:
                        bridged_tool = _build_bridged_mcp_tool(
                            server_name=cfg.name,
                            raw_tool_name=valid_tname,
                            description=str(entry.get("description") or ""),
                            input_schema=entry.get("inputSchema"),
                            client=client,
                            offload_dir=offload_dir,
                        )
                    except Exception as exc:  # noqa: BLE001
                        err_detail = redact_mcp_text(f"{type(exc).__name__}: {exc}", cfg.secret_values)
                        tool_rejections.append(f"工具 {valid_tname} 桥接失败（已拒收）：{err_detail}")
                        continue
                    seen_bridged.add(bridged_name)
                    server_tools.append(bridged_tool)
            except Exception as exc:  # noqa: BLE001
                if client is not None:
                    try:
                        client.close()
                    except Exception:  # noqa: BLE001
                        pass
                err_msg = redact_mcp_text(f"{type(exc).__name__}: {exc}", cfg.secret_values)
                manager._server_errors[cfg.name] = err_msg
                logger.warning("MCP 服务器 %r 启动、握手或工具桥接失败（已隔离）：%s", cfg.name, err_msg)
                continue

            if tool_rejections:
                manager._server_errors[cfg.name] = "; ".join(tool_rejections)
                logger.warning("MCP 服务器 %r 部分工具未通过安全校验：%s", cfg.name, "; ".join(tool_rejections))

            if not server_tools and tool_rejections:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
                continue

            manager._clients[cfg.name] = client
            manager._tools.extend(server_tools)

        return manager

    # 产出全部已桥接的 MCP Tool 实例列表（供 ToolsetProvider 契约使用）
    def build_tools(self, context: Mapping[str, object] | None = None) -> list[Tool]:
        del context
        return list(self._tools)

    # 安全向目标 ToolRegistry 注册全部桥接工具，若与既有内置/插件工具重名则 fail-closed 拒收冲突项
    def register_into(
        self,
        registry: ToolRegistry,
        *,
        context: Mapping[str, object] | None = None,
    ) -> None:
        for item in self.build_tools(context=context):
            if registry.metadata(item.name) is not None:
                err = f"MCP 命名空间冲突，已拒绝覆盖已有工具：{item.name}"
                self._server_errors.setdefault(item.name, err)
                logger.warning("%s", err)
                continue
            registry.register(item)

    # 返回纯脱敏的只读运行态状态快照（供 AssistantApp.runtime_status_snapshot 共享，绝不含任何密钥）
    def status_snapshot(self) -> dict[str, object]:
        return {
            "enabled": bool(self.configured),
            "connected_servers": sorted(self._clients),
            "tool_count": len(self._tools),
            "config_error": self._config_error,
            "server_errors": dict(self._server_errors),
        }

    # 幂等回收全部已连接 MCP 客户端与子进程组资源
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for client in list(self._clients.values()):
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        self._clients.clear()
