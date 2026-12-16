"""固定 argv 白名单命令加载器、子进程执行器与总配置解析。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

from personal_assistant.agent.plugins import (
    ObserverProtocol,
    PluginManager,
    RetrieverProtocol,
)
from personal_assistant.agent.tools import (
    Tool,
    ToolExecutionResult,
    ToolRegistry,
    ToolsetProvider,
    build_tool,
)
from personal_assistant.ai import (
    ApiProviderRegistry,
    ModelInvoker,
    ModelProfile,
    ModelsConfig,
    default_registry,
    from_env,
    from_model_profile,
)
from personal_assistant.ai.providers import (
    AnthropicMessagesProvider,
    AsyncProviderHttpClient,
    GoogleGenAIProvider,
    OpenAICompletionsProvider,
    OpenAIReasoningProvider,
)
from personal_assistant.shared.output_truncation import truncate_or_offload
from personal_assistant.shared.primitives import (
    REPO_ROOT,
    atomic_write_text,
    ensure_private_dir,
    normalize_unfollowed_path,
    reject_symlink,
    require_positive_int,
)

COMMAND_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
PLACEHOLDER_RE = re.compile(r"^\{([a-z][a-z0-9_]*)\}$")
FORBIDDEN_CHARS_RE = re.compile(r"[\x00\r\n]")
_API_KEY_URL_PREFIXES = (
    "http://",
    "https://",
    "socks://",
    "socks4://",
    "socks4a://",
    "socks5://",
    "socks5h://",
    "ws://",
    "wss://",
)
_TELEGRAM_BOT_TOKEN_RE = re.compile(r"^\d{6,}:[A-Za-z0-9_-]{20,}$")
_RESERVED_LOCAL_OVERLAY_KEYS: frozenset[str] = frozenset(
    {"enabled_tools", "plugins", "files", "commands"}
)
_LOCAL_OVERLAY_LIST_KEYS: frozenset[str] = frozenset(
    {"extra_plugins", "extra_enabled_tools", "extra_commands"}
)


# 判断子进程 stdout/stderr 管道是否全部到达 EOF（只要未 EOF 即表明仍有后代进程持管钉住 PGID）
def _pipes_at_eof(proc: asyncio.subprocess.Process) -> bool:
    stdout_eof = proc.stdout is None or proc.stdout.at_eof()
    stderr_eof = proc.stderr is None or proc.stderr.at_eof()
    return stdout_eof and stderr_eof


# 进程未退出或管道未 EOF（后代仍钉住独立 PGID）时立即终止进程组，既灭活孤儿孙进程又防已退出且 EOF 后的 PID 复用误杀
def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None and _pipes_at_eof(proc):
        return
    pid = proc.pid
    if pid is not None and hasattr(os, "killpg"):
        try:
            os.killpg(pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()


# 强杀进程组后有界排空标准输出/错误管道并回收子进程，避免超时或取消触发管道 ResourceWarning
async def _reap_process_and_pipes(proc: asyncio.subprocess.Process) -> None:
    # 排空单条管道剩余字节直至 EOF，确保底层 transport 干净关闭
    async def _drain(stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        with contextlib.suppress(Exception):
            while not stream.at_eof():
                chunk = await stream.read(4096)
                if not chunk:
                    break

    # 并发排空双管道并等待主进程退出回收
    async def _reap() -> None:
        await asyncio.gather(_drain(proc.stdout), _drain(proc.stderr), proc.wait())

    with contextlib.suppress(Exception):
        await asyncio.wait_for(_reap(), timeout=1.0)


# 单源校验模型 API Key（供配置保存与连通测试共用）：拦截网址/代理地址、Telegram 机器人 Token 及空白/控制字符
def validate_model_api_key(api_key: str) -> str:
    if not isinstance(api_key, str):
        raise ValueError("API Key 必须是字符串。")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key):
        raise ValueError("API Key 不能包含换行、制表符或控制字符，请重新粘贴纯密钥。")
    clean = api_key.strip(" ")
    if not clean:
        return ""
    if any(ch.isspace() for ch in clean):
        raise ValueError("API Key 不能包含空白字符，请重新粘贴纯密钥。")
    if clean.lower().startswith(_API_KEY_URL_PREFIXES):
        raise ValueError(
            "填的像是网址或代理地址，不是模型 API Key；代理地址请填在「Telegram 主动值班」里。"
        )
    if _TELEGRAM_BOT_TOKEN_RE.fullmatch(clean):
        raise ValueError("填的像是 Telegram 机器人 Token，不是模型 API Key。")
    return clean


# 固定命令模板中单个占位符参数的约束规则（描述、枚举白名单、正则格式）
@dataclass(frozen=True)
class ParamSpec:
    description: str
    enum: tuple[str, ...] = ()
    pattern: str = ""

    # 校验并清洗模型传入的参数值，拦截换行/NUL/非法枚举及不匹配正则的输入
    def validate(self, value: str) -> str:
        text = value.strip()
        if not text or FORBIDDEN_CHARS_RE.search(text):
            raise ValueError("参数必须是非空单行文本。")
        if self.enum and text not in self.enum:
            raise ValueError(f"参数只能是：{', '.join(self.enum)}")
        if self.pattern and not re.fullmatch(self.pattern, text):
            raise ValueError("参数格式不符合要求。")
        return text


# 一条白名单外部命令的完整规格（固定 argv 模板、工作目录、超时与输出上限）
@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str
    argv: tuple[str, ...]
    params: dict[str, ParamSpec]
    cwd: Path
    timeout: float = 10.0
    max_output_bytes: int = 8192
    offload_dir: Path | None = None

    # 返回注册到工具表中的统一名称（带 cmd_ 前缀）
    @property
    def tool_name(self) -> str:
        return f"cmd_{self.name}"

    # 用校验通过的参数值填充 argv 占位符，生成最终可执行参数数组
    def build_argv(self, values: dict[str, str]) -> tuple[str, ...]:
        if set(values) != set(self.params):
            raise ValueError(f"参数必须正好是：{', '.join(self.params) or '（无）'}")
        resolved = {name: spec.validate(values[name]) for name, spec in self.params.items()}
        final: list[str] = []
        for part in self.argv:
            match = PLACEHOLDER_RE.fullmatch(part)
            final.append(resolved[match.group(1)] if match else part)
        return tuple(final)

    # 以原生 asyncio.create_subprocess_exec 和精简环境变量白名单异步安全执行命令，超时或取消时立即终止进程组
    async def run(self, **values: str) -> ToolExecutionResult:
        try:
            argv = self.build_argv(values)
        except ValueError as error:
            return ToolExecutionResult(content=f"错误：{error}", is_error=True)

        executable = shutil.which(argv[0]) if not Path(argv[0]).is_absolute() else argv[0]
        if not executable:
            return ToolExecutionResult(content=f"错误：找不到可执行程序 {argv[0]}。", is_error=True)

        env = {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "HOME": str(self.cwd),
            "TMPDIR": tempfile.gettempdir(),
        }
        try:
            proc = await asyncio.create_subprocess_exec(
                executable,
                *argv[1:],
                cwd=self.cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
        except OSError as error:
            return ToolExecutionResult(content=f"错误：命令启动失败（{error}）。", is_error=True)

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.timeout,
            )
        except TimeoutError:
            _kill_process_group(proc)
            await _reap_process_and_pipes(proc)
            return ToolExecutionResult(content=f"错误：命令执行超时（>{self.timeout:g}s）。", is_error=True)
        except asyncio.CancelledError:
            # 同步先杀进程组再有界排空管道与回收子进程，防止事件循环取消留下孤儿孙进程或 ResourceWarning
            _kill_process_group(proc)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(_reap_process_and_pipes(proc)), timeout=1.0)
            raise

        returncode = proc.returncode if proc.returncode is not None else -1
        clean_out = stdout_bytes.decode("utf-8", errors="replace").strip()
        clean_err = stderr_bytes.decode("utf-8", errors="replace").strip()
        sections: list[str] = []
        if clean_out:
            sections.append(clean_out)
        if clean_err:
            sections.append(f"stderr:\n{clean_err}")
        if not sections:
            content = f"退出码：{returncode}"
        else:
            body = truncate_or_offload(
                "\n".join(sections),
                self.max_output_bytes,
                tag=f"cmd-{self.name}",
                mode="head_tail",
                offload_dir=self.offload_dir,
            )
            content = f"退出码：{returncode}\n{body}"
        return ToolExecutionResult(
            content=content,
            is_error=(returncode != 0),
            details={"returncode": returncode},
        )

    # 统一通过 build_tool 将当前命令规格包装成纯净 Tool 值对象（隔离执行期上下文，支持绑定专属 offload_dir）
    def to_tool(self, *, offload_dir: Path | None = None) -> Tool:
        bound_spec = (
            replace(self, offload_dir=offload_dir)
            if offload_dir is not None and self.offload_dir is None
            else self
        )
        param_desc = {name: spec.description for name, spec in bound_spec.params.items()}
        param_enums = {name: spec.enum for name, spec in bound_spec.params.items() if spec.enum}
        cmd_preview = " ".join(bound_spec.argv)
        return build_tool(
            bound_spec.run,
            name=bound_spec.tool_name,
            description=f"执行固定白名单命令 `{cmd_preview}`。{bound_spec.description}",
            parameters=param_desc,
            param_enums=param_enums or None,
            risk="exec",
            label=f"命令:{bound_spec.name}",
            accept_context=False,
        )


# 固定命令工具集提供方（继承 ToolsetProvider）：按统一上下文将 commands 适配为纯净 Tool 列表
@dataclass(frozen=True)
class CommandToolsetProvider(ToolsetProvider):
    commands: tuple[CommandSpec, ...]

    # 按运行时上下文（如 offload_dir）通过 build_tool 构建全部命令 Tool 实例
    def build_tools(self, context: Mapping[str, object] | None = None) -> list[Tool]:
        raw_offload = context.get("offload_dir") if context is not None else None
        offload_dir = Path(str(raw_offload)).resolve() if isinstance(raw_offload, (str, Path)) else None
        return [spec.to_tool(offload_dir=offload_dir) for spec in self.commands]


# 解析并严格校验 tools.json 中 commands 数组里的单条命令配置
def _parse_command_spec(raw: object, project_root: Path) -> tuple[CommandSpec, bool]:
    if not isinstance(raw, dict):
        raise ValueError("commands 项必须是对象。")
    name = raw.get("name")
    if not isinstance(name, str) or not COMMAND_NAME_RE.fullmatch(name):
        raise ValueError(f"命令名不合法：{name!r}")
    argv = raw.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
        raise ValueError(f"{name}: argv 必须是非空字符串数组。")
    if any(FORBIDDEN_CHARS_RE.search(part) for part in argv):
        raise ValueError(f"{name}: argv 不能包含换行或 NUL。")

    raw_params = raw.get("params") or {}
    if not isinstance(raw_params, dict):
        raise ValueError(f"{name}: params 必须是对象。")
    params: dict[str, ParamSpec] = {}
    for pname, pval in raw_params.items():
        if not isinstance(pname, str) or not COMMAND_NAME_RE.fullmatch(pname) or not isinstance(pval, dict):
            raise ValueError(f"{name}: 参数定义不合法：{pname!r}")
        enum_raw = pval.get("enum", [])
        if not isinstance(enum_raw, list) or not all(isinstance(v, str) and v for v in enum_raw):
            raise ValueError(f"{name}.{pname}: enum 必须是非空字符串数组。")
        pattern = pval.get("pattern", "")
        if not isinstance(pattern, str):
            raise ValueError(f"{name}.{pname}: pattern 必须是字符串。")
        params[pname] = ParamSpec(
            description=str(pval.get("description", pname)),
            enum=tuple(enum_raw),
            pattern=pattern,
        )

    placeholders: list[str] = []
    for idx, part in enumerate(argv):
        match = PLACEHOLDER_RE.fullmatch(part)
        if match:
            if idx == 0:
                raise ValueError(f"{name}: 可执行文件位置不能使用占位符。")
            placeholders.append(match.group(1))
    if set(placeholders) != set(params) or len(placeholders) != len(set(placeholders)):
        raise ValueError(f"{name}: argv 占位符必须与 params 一一对应。")

    cwd_raw = raw.get("cwd", ".")
    if not isinstance(cwd_raw, str) or not cwd_raw.strip():
        raise ValueError(f"{name}: cwd 必须是非空字符串。")
    cwd_rel = Path(cwd_raw)
    if cwd_rel.is_absolute() or ".." in cwd_rel.parts:
        raise ValueError(f"{name}: cwd 必须是项目内相对路径：{cwd_raw}")
    cwd = (project_root / cwd_rel).resolve()
    if not cwd.is_relative_to(project_root) or not cwd.is_dir():
        raise ValueError(f"{name}: cwd 不存在或超出项目范围：{cwd_raw}")

    timeout = raw.get("timeout", 10)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not (0 < timeout <= 120):
        raise ValueError(f"{name}: timeout 必须在 (0, 120] 秒之间。")
    max_output = require_positive_int(raw.get("max_output_bytes", 8192), f"{name}: max_output_bytes")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{name}: enabled 必须是布尔值。")

    spec = CommandSpec(
        name=name,
        description=str(raw.get("description", "")),
        argv=tuple(argv),
        params=params,
        cwd=cwd,
        timeout=float(timeout),
        max_output_bytes=max_output,
    )
    return spec, enabled


# 严格比对两个模型接口地址是否指向同一协议、主机、有效端口、认证信息与规范化路径（防跨上游密钥外泄）
def _is_same_upstream_url(saved_url: str, candidate_url: str) -> bool:
    s_raw = saved_url.strip()
    c_raw = candidate_url.strip()
    if not s_raw or not c_raw:
        return False
    try:
        s = urlsplit(s_raw)
        c = urlsplit(c_raw)
    except ValueError:
        return False
    s_scheme = s.scheme.lower()
    c_scheme = c.scheme.lower()
    if s_scheme not in {"http", "https"} or s_scheme != c_scheme:
        return False
    if not s.hostname or not c.hostname or s.hostname.lower() != c.hostname.lower():
        return False
    try:
        s_raw_port = s.port
        c_raw_port = c.port
    except ValueError:
        return False
    if s_raw_port == 0 or c_raw_port == 0:
        return False
    s_port = s_raw_port if s_raw_port is not None else (443 if s_scheme == "https" else 80)
    c_port = c_raw_port if c_raw_port is not None else (443 if c_scheme == "https" else 80)
    if s_port != c_port:
        return False
    if (s.username or "") != (c.username or "") or (s.password or "") != (c.password or ""):
        return False
    if s.path.rstrip("/") != c.path.rstrip("/"):
        return False
    if s.query != c.query or s.fragment != c.fragment:
        return False
    return True


# 将单个 ModelProfile 还原为可落盘 models.json 与 DSL 往返渲染的标准字段字典
def _profile_to_compiled_dict(profile: ModelProfile) -> dict[str, object]:
    entry: dict[str, object] = {
        "api": profile.api,
        "base_url": profile.base_url,
        "model": profile.model,
        "temperature": profile.temperature,
    }
    if profile.api_key.strip():
        entry["api_key"] = profile.api_key.strip()
    if profile.key_env.strip():
        entry["key_env"] = profile.key_env.strip()
    if profile.max_tokens is not None:
        entry["max_tokens"] = profile.max_tokens
    if profile.context_window is not None:
        entry["context_window"] = profile.context_window
    if profile.reasoning != "off":
        entry["reasoning"] = profile.reasoning
    if profile.cache_retention != "short":
        entry["cache_retention"] = profile.cache_retention
    return entry


# 将完整 ModelsConfig 还原为标准编译字典（保留全部模型顺序与命名角色槽位）
def _models_config_to_compiled_dict(cfg: ModelsConfig) -> dict[str, object]:
    compiled: dict[str, object] = {
        "default": cfg.default,
        "models": {
            alias: _profile_to_compiled_dict(profile)
            for alias, profile in cfg.models.items()
        },
    }
    if cfg.roles:
        compiled["roles"] = dict(cfg.roles)
    return compiled


# 以 0600 仅属主可读权限原子落盘私密 JSON 配置（如编译后的 config/models.json）
def _atomic_write_private_json(target: Path, data: dict[str, object]) -> None:
    atomic_write_text(target, json.dumps(data, ensure_ascii=False, indent=2) + "\n", mode=0o600)


# 校验并合并可选的本地工具叠加配置 tools.local.json（拒绝软链与核心保留键覆写，仅允许增量追加与扩展配置段）
def _apply_local_tools_overlay(
    local_overlay_path: Path,
    *,
    raw: dict[str, object],
    enabled_list: list[str],
    plugins_list: list[str],
    commands_list: list[object],
) -> None:
    raw_path = Path(local_overlay_path)
    reject_symlink(raw_path, "本地工具叠加配置 tools.local.json")
    overlay_target = normalize_unfollowed_path(raw_path)
    reject_symlink(overlay_target, "本地工具叠加配置 tools.local.json")
    if not overlay_target.exists():
        return
    if not overlay_target.is_file():
        raise ValueError(f"本地工具叠加配置不是有效文件：{overlay_target}")

    overlay_obj = json.loads(overlay_target.read_text(encoding="utf-8"))
    if not isinstance(overlay_obj, dict):
        raise ValueError("tools.local.json 顶层必须是 JSON 对象。")

    forbidden_keys = sorted(_RESERVED_LOCAL_OVERLAY_KEYS.intersection(overlay_obj))
    if forbidden_keys:
        joined = ", ".join(forbidden_keys)
        raise ValueError(
            f"tools.local.json 禁止覆盖核心保留键（{joined}）："
            "严禁覆写 files 沙箱文件边界；增量扩展请改用 extra_plugins / extra_enabled_tools / extra_commands。"
        )

    if "extra_plugins" in overlay_obj:
        extra_plugins = overlay_obj["extra_plugins"]
        if not isinstance(extra_plugins, list) or not all(
            isinstance(x, str) and x.strip() for x in extra_plugins
        ):
            raise ValueError("tools.local.json 的 extra_plugins 必须是非空字符串数组。")
        for entry in extra_plugins:
            clean_plugin = entry.strip()
            if clean_plugin not in plugins_list:
                plugins_list.append(clean_plugin)

    if "extra_enabled_tools" in overlay_obj:
        extra_enabled = overlay_obj["extra_enabled_tools"]
        if not isinstance(extra_enabled, list) or not all(
            isinstance(x, str) and x.strip() for x in extra_enabled
        ):
            raise ValueError("tools.local.json 的 extra_enabled_tools 必须是非空字符串数组。")
        for tool_name in extra_enabled:
            clean_tool = tool_name.strip()
            if clean_tool not in enabled_list:
                enabled_list.append(clean_tool)

    if "extra_commands" in overlay_obj:
        extra_commands = overlay_obj["extra_commands"]
        if not isinstance(extra_commands, list):
            raise ValueError("tools.local.json 的 extra_commands 必须是数组。")
        commands_list.extend(extra_commands)

    for sec_key, sec_val in overlay_obj.items():
        if sec_key in _LOCAL_OVERLAY_LIST_KEYS:
            continue
        if not isinstance(sec_val, dict):
            raise ValueError(f"tools.local.json 的扩展配置段 {sec_key!r} 必须是 JSON 对象。")
        existing_sec = raw.get(sec_key)
        if isinstance(existing_sec, dict):
            raw[sec_key] = {**existing_sec, **sec_val}
        else:
            raw[sec_key] = dict(sec_val)


# 将业务路径与 tools.json 各字典配置段组装为传给 PluginContext / build_tools 的命名绑定表
def _build_plugin_bindings(
    *,
    project_root: Path,
    config_path: Path | None,
    raw_config: Mapping[str, object],
    data_root: Path | None = None,
    tool_context: Mapping[str, object] | None = None,
) -> dict[str, object]:
    resolved_data = data_root.resolve() if data_root is not None else None
    offload_dir = (resolved_data / "workspace" / "tool_outputs") if resolved_data is not None else None
    bindings: dict[str, object] = {
        "project_root": project_root,
        "config_path": config_path,
        "data_root": resolved_data,
        "offload_dir": offload_dir,
    }
    for sec_name, sec_val in raw_config.items():
        if isinstance(sec_val, Mapping):
            bindings[f"{sec_name}_config"] = dict(sec_val)
    if tool_context:
        bindings.update(tool_context)
    return bindings


# config/tools.json 的完整配置对象（管理白名单、插件管理器、检索/配置编译/观测插件、文件策略与固定命令）
@dataclass(frozen=True)
class ToolsConfig:
    enabled_tools: tuple[str, ...]
    files: dict[str, object]
    commands: tuple[CommandSpec, ...]
    plugin_manager: PluginManager
    plugins: tuple[str, ...] = ()
    retrieval: dict[str, object] = field(default_factory=dict)
    telemetry: dict[str, object] = field(default_factory=dict)
    project_root: Path = REPO_ROOT
    config_path: Path | None = None
    raw_config: dict[str, object] = field(default_factory=dict)
    restrict_tools: bool = True

    # 构造未加载 tools.json 时的缺省空配置（放行内置工具集，避免上层散落 None 分支）
    @classmethod
    def empty(cls, project_root: Path = REPO_ROOT) -> "ToolsConfig":
        root = project_root.resolve()
        return cls(
            enabled_tools=(),
            files={},
            commands=(),
            plugin_manager=PluginManager(project_root=root),
            project_root=root,
            restrict_tools=False,
        )

    # 从 tools.json 读取白名单配置（可选叠加 local_overlay_path 增量插件/工具/命令与配置段），并经 PluginManager 加载插件
    @classmethod
    def load(
        cls,
        config_path: Path,
        project_root: Path | None = None,
        *,
        local_overlay_path: Path | None = None,
    ) -> "ToolsConfig":
        resolved_cfg = config_path.resolve()
        root = (project_root or resolved_cfg.parent.parent).resolve()
        raw_loaded = json.loads(resolved_cfg.read_text(encoding="utf-8"))
        if not isinstance(raw_loaded, dict):
            raise ValueError("tools.json 顶层必须是 JSON 对象。")
        raw: dict[str, object] = dict(raw_loaded)

        enabled_raw = raw.get("enabled_tools", [])
        if not isinstance(enabled_raw, list) or not all(isinstance(x, str) and x for x in enabled_raw):
            raise ValueError("enabled_tools 必须是字符串数组。")
        enabled_list: list[str] = list(enabled_raw)

        plugins_raw = raw.get("plugins", [])
        if not isinstance(plugins_raw, list) or not all(isinstance(x, str) and x for x in plugins_raw):
            raise ValueError("plugins 必须是字符串数组。")
        plugins_list: list[str] = list(plugins_raw)

        files_raw = raw.get("files", {})
        if not isinstance(files_raw, dict):
            raise ValueError("files 必须是 JSON 对象。")

        commands_raw = raw.get("commands", [])
        if not isinstance(commands_raw, list):
            raise ValueError("commands 必须是数组。")
        commands_list: list[object] = list(commands_raw)

        if local_overlay_path is not None:
            _apply_local_tools_overlay(
                local_overlay_path,
                raw=raw,
                enabled_list=enabled_list,
                plugins_list=plugins_list,
                commands_list=commands_list,
            )

        raw["enabled_tools"] = list(enabled_list)
        raw["plugins"] = list(plugins_list)

        retrieval_raw = raw.get("retrieval", {})
        if not isinstance(retrieval_raw, dict):
            raise ValueError("retrieval 必须是 JSON 对象。")

        telemetry_raw = raw.get("telemetry", {})
        if not isinstance(telemetry_raw, dict):
            raise ValueError("telemetry 必须是 JSON 对象。")

        commands: list[CommandSpec] = []
        seen: set[str] = set()
        for item in commands_list:
            spec, enabled = _parse_command_spec(item, root)
            if spec.name in seen:
                raise ValueError(f"重复的命令名：{spec.name}")
            seen.add(spec.name)
            if enabled:
                commands.append(spec)

        init_bindings = _build_plugin_bindings(
            project_root=root,
            config_path=resolved_cfg,
            raw_config=raw,
        )
        manager = PluginManager.from_entries(
            plugins_list,
            root,
            config=dict(raw),
            bindings=init_bindings,
        )

        return cls(
            enabled_tools=tuple(enabled_list),
            files=dict(files_raw),
            commands=tuple(commands),
            plugin_manager=manager,
            plugins=tuple(plugins_list),
            retrieval=dict(retrieval_raw),
            telemetry=dict(telemetry_raw),
            project_root=root,
            config_path=resolved_cfg,
            raw_config=dict(raw),
        )

    # 按 telemetry 配置实例化全部已注册的观测插件；telemetry.enabled=false 时返回空列表
    def build_observers(self) -> list[ObserverProtocol]:
        if self.telemetry.get("enabled") is False:
            return []
        cfg = dict(self.telemetry)
        instances: list[ObserverProtocol] = []
        for name, factory in sorted(self.plugin_manager.observers.items()):
            obs = factory(cfg)
            if not isinstance(obs, ObserverProtocol):
                raise TypeError(f"观测插件 {name!r} 返回值未实现 ObserverProtocol。")
            instances.append(obs)
        return instances

    # 加载模型配置：优先通过 models_dsl 插件编译 models.dsl（可选原子落盘为 0600 权限的 models.json），否则直接读 models.json
    def load_models_config(
        self,
        config_dir: Path | None = None,
        *,
        write_json: bool = False,
    ) -> ModelsConfig | None:
        if config_dir is None:
            if self.config_path is None:
                return None
            cfg_dir = normalize_unfollowed_path(self.config_path.parent)
        else:
            cfg_dir = normalize_unfollowed_path(config_dir)
        reject_symlink(cfg_dir, "配置目录")
        dsl_path = cfg_dir / "models.dsl"
        json_path = cfg_dir / "models.json"
        reject_symlink(dsl_path, "模型配置文件 models.dsl")
        reject_symlink(json_path, "模型配置文件 models.json")
        if dsl_path.is_file():
            compiler = self.plugin_manager.compilers.get("models_dsl")
            if compiler is None:
                raise ValueError("发现 config/models.dsl，但未加载 models_dsl 编译插件。")
            compiled = compiler.compile(dsl_path.read_text(encoding="utf-8"), dsl_path.name)
            models_cfg = ModelsConfig.from_dict(compiled)
            if write_json:
                ensure_private_dir(cfg_dir, label="配置目录")
                _atomic_write_private_json(json_path, compiled)
            return models_cfg
        if json_path.is_file():
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            return ModelsConfig.from_dict(raw)
        return None

    # 获取 models_dsl 插件暴露的内置厂商预设目录，供终端向导与网页设置表单展示
    def model_presets(self) -> list[dict[str, object]]:
        compiler = self.plugin_manager.compilers.get("models_dsl")
        return list(compiler.presets()) if compiler is not None else []

    # 校验 API Key 防误填并在内存中编译候选模型配置（零写盘，供保存与连通性测试单源复用）
    def compile_model_setup(
        self,
        *,
        preset: str,
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        name: str = "",
        api: str = "",
        temperature: float = 0.2,
    ) -> tuple[str, dict[str, object], ModelsConfig]:
        compiler = self.plugin_manager.compilers.get("models_dsl")
        if compiler is None:
            raise ValueError("未加载 models_dsl 配置插件，无法自动生成模型配置。")
        clean_key = validate_model_api_key(api_key)
        dsl_text = compiler.render(
            preset=preset,
            api_key=clean_key,
            model=model,
            base_url=base_url,
            name=name,
            api=api,
            temperature=temperature,
        )
        compiled = compiler.compile(dsl_text, "models.dsl")
        models_cfg = ModelsConfig.from_dict(compiled)
        return dsl_text, compiled, models_cfg

    # 校验目标槽位是否与已保存配置满足「同别名 + 同协议 api + 同规范化上游地址」，仅在完全同源时返回可复用档案
    def _resolve_saved_profile_for_reuse(
        self,
        config_dir: Path | None,
        *,
        preset: str,
        base_url: str = "",
        name: str = "",
        api: str = "",
        saved_cfg: ModelsConfig | None = None,
    ) -> ModelProfile | None:
        cfg = saved_cfg
        if cfg is None:
            if config_dir is None:
                return None
            try:
                cfg = self.load_models_config(config_dir)
            except ValueError:
                return None
        if cfg is None:
            return None
        matched = self._match_preset(preset)
        preset_id = str(matched.get("id") or "").strip().lower() if matched is not None else ""
        raw_name = name.strip(" \t")
        saved_profile = cfg.models.get(raw_name) if raw_name else None
        if saved_profile is None:
            target_name = raw_name.lower() or preset_id or "custom"
            saved_profile = cfg.models.get(target_name)
        if saved_profile is None:
            return None
        candidate_url = (
            base_url.strip() or (str(matched.get("base_url") or "").strip() if matched is not None else "")
        )
        if not _is_same_upstream_url(saved_profile.base_url, candidate_url):
            return None
        candidate_api = (
            api.strip().lower()
            or (str(matched.get("api") or "").strip().lower() if matched is not None else "")
            or "openai-completions"
        )
        if saved_profile.api.strip().lower() != candidate_api:
            return None
        return saved_profile

    # 在留空 api_key 时按同模型别名、同协议 api 且同规范化上游地址安全解析已存密钥（严禁跨 provider / 跨主机复用）
    def resolve_saved_api_key(
        self,
        config_dir: Path | None,
        *,
        preset: str,
        base_url: str = "",
        name: str = "",
        api: str = "",
    ) -> str:
        saved_profile = self._resolve_saved_profile_for_reuse(
            config_dir,
            preset=preset,
            base_url=base_url,
            name=name,
            api=api,
        )
        if saved_profile is None:
            return ""
        return saved_profile.resolve_api_key()

    # 将已验证的完整模型配置字典同步无损写入 0600 权限的 models.dsl（如已加载编译器）与 models.json
    def _write_models_config_atomic(
        self,
        config_dir: Path,
        compiled_dict: dict[str, object],
        *,
        pre_rendered_dsl: str | None = None,
    ) -> ModelsConfig:
        cfg_dir_norm = normalize_unfollowed_path(config_dir)
        reject_symlink(cfg_dir_norm, "用户配置目录")
        dsl_path = cfg_dir_norm / "models.dsl"
        json_path = cfg_dir_norm / "models.json"
        reject_symlink(dsl_path, "模型配置文件 models.dsl")
        reject_symlink(json_path, "模型配置文件 models.json")

        compiler = self.plugin_manager.compilers.get("models_dsl")
        final_dsl: str | None = None
        final_compiled: dict[str, object]
        if compiler is not None:
            final_dsl = (
                pre_rendered_dsl
                if pre_rendered_dsl is not None
                else compiler.render_config(compiled_dict)
            )
            final_compiled = compiler.compile(final_dsl, "models.dsl")
            models_cfg = ModelsConfig.from_dict(final_compiled)
        elif dsl_path.is_file():
            raise ValueError("发现 models.dsl 但未加载 models_dsl 配置插件，无法安全写入。")
        else:
            models_cfg = ModelsConfig.from_dict(compiled_dict)
            final_compiled = _models_config_to_compiled_dict(models_cfg)

        cfg_dir = ensure_private_dir(cfg_dir_norm, label="用户配置目录")
        dsl_path = cfg_dir / "models.dsl"
        json_path = cfg_dir / "models.json"
        reject_symlink(dsl_path, "模型配置文件 models.dsl")
        reject_symlink(json_path, "模型配置文件 models.json")
        if final_dsl is not None:
            atomic_write_text(dsl_path, final_dsl, mode=0o600)
        _atomic_write_private_json(json_path, final_compiled)
        return models_cfg

    # 非破坏性更新或新增单个模型配置并原子落盘为 0600 权限的 models.dsl 与 models.json（保留既有模型、别名与角色槽位）
    def save_model_setup(
        self,
        config_dir: Path,
        *,
        preset: str,
        api_key: str = "",
        model: str = "",
        base_url: str = "",
        name: str = "",
        api: str = "",
        temperature: float | None = None,
    ) -> ModelsConfig:
        compiler = self.plugin_manager.compilers.get("models_dsl")
        if compiler is None:
            raise ValueError("未加载 models_dsl 配置插件，无法自动生成模型配置。")

        cfg_dir_norm = normalize_unfollowed_path(config_dir)
        reject_symlink(cfg_dir_norm, "用户配置目录")
        reject_symlink(cfg_dir_norm / "models.dsl", "模型配置文件 models.dsl")
        reject_symlink(cfg_dir_norm / "models.json", "模型配置文件 models.json")
        existing_cfg = self.load_models_config(cfg_dir_norm)

        clean_key = validate_model_api_key(api_key)
        reusable_profile = self._resolve_saved_profile_for_reuse(
            cfg_dir_norm,
            preset=preset,
            base_url=base_url,
            name=name,
            api=api,
            saved_cfg=existing_cfg,
        )
        preserved_key_env = ""
        effective_key = clean_key
        if not effective_key:
            if (
                reusable_profile is not None
                and not reusable_profile.api_key.strip()
                and reusable_profile.key_env.strip()
            ):
                if not reusable_profile.resolve_api_key():
                    raise ValueError(
                        f"模型 {reusable_profile.name!r} 依赖的环境变量 {reusable_profile.key_env!r} 未设置，"
                        "无法留空复用密钥，请先设置环境变量或填写新的 API Key。"
                    )
                preserved_key_env = reusable_profile.key_env.strip()
            else:
                effective_key = self.resolve_saved_api_key(
                    cfg_dir_norm,
                    preset=preset,
                    base_url=base_url,
                    name=name,
                    api=api,
                )

        effective_temp = (
            temperature
            if temperature is not None
            else (reusable_profile.temperature if reusable_profile is not None else 0.2)
        )
        matched = self._match_preset(preset)
        effective_name = (
            reusable_profile.name
            if reusable_profile is not None and name.strip(" \t")
            else name
        )

        if preserved_key_env and reusable_profile is not None:
            resolved_model = (
                model.strip()
                or (str(matched.get("default_model") or "").strip() if matched is not None else "")
                or reusable_profile.model
            )
            resolved_url = base_url.strip() or reusable_profile.base_url
            candidate_cw: int | None = None
            if matched is not None and resolved_model == str(matched.get("default_model") or "").strip():
                raw_cw = matched.get("context_window")
                if isinstance(raw_cw, int) and not isinstance(raw_cw, bool):
                    candidate_cw = raw_cw
            elif resolved_model == reusable_profile.model:
                candidate_cw = reusable_profile.context_window
            candidate_raw: dict[str, object] = {
                "api": reusable_profile.api,
                "base_url": resolved_url,
                "model": resolved_model,
                "key_env": preserved_key_env,
                "temperature": effective_temp,
                "max_tokens": reusable_profile.max_tokens,
                "context_window": candidate_cw,
                "reasoning": reusable_profile.reasoning,
                "cache_retention": reusable_profile.cache_retention,
            }
            target_alias = reusable_profile.name
            target_profile = ModelProfile.from_dict(target_alias, candidate_raw)
            candidate_dsl: str | None = None
        else:
            candidate_dsl, _, candidate_cfg = self.compile_model_setup(
                preset=preset,
                api_key=effective_key,
                model=model,
                base_url=base_url,
                name=effective_name,
                api=api,
                temperature=effective_temp,
            )
            target_alias = candidate_cfg.default
            target_profile = candidate_cfg.get_profile(target_alias)
            if not target_profile.api_key.strip() and not target_profile.key_env.strip():
                raise ValueError(
                    "缺少 API Key：首次配置、更换模型厂商或修改接口地址时必须填写 API Key，不能复用旧配置密钥。"
                )
            if reusable_profile is not None:
                preserved_cw = (
                    target_profile.context_window
                    if target_profile.context_window is not None
                    else (
                        reusable_profile.context_window
                        if target_profile.model == reusable_profile.model
                        else None
                    )
                )
                target_profile = replace(
                    target_profile,
                    max_tokens=reusable_profile.max_tokens,
                    context_window=preserved_cw,
                    reasoning=reusable_profile.reasoning,
                    cache_retention=reusable_profile.cache_retention,
                )

        if existing_cfg is None:
            merged_models: dict[str, dict[str, object]] = {
                target_alias: _profile_to_compiled_dict(target_profile)
            }
            merged_dict: dict[str, object] = {
                "default": target_alias,
                "models": merged_models,
            }
            return self._write_models_config_atomic(
                cfg_dir_norm,
                merged_dict,
                pre_rendered_dsl=candidate_dsl if reusable_profile is None else None,
            )

        merged_models = {
            alias: _profile_to_compiled_dict(profile)
            for alias, profile in existing_cfg.models.items()
        }
        merged_models[target_alias] = _profile_to_compiled_dict(target_profile)
        merged_dict = {
            "default": target_alias,
            "models": merged_models,
        }
        if existing_cfg.roles:
            merged_dict["roles"] = dict(existing_cfg.roles)
        return self._write_models_config_atomic(cfg_dir_norm, merged_dict)

    # 无损切换已配置模型中的默认模型并原子持久化（保留全部模型配置、别名及 consolidator/watch 角色槽位）
    def switch_default_model(
        self,
        config_dir: Path,
        model_name: str,
        *,
        env: Mapping[str, str] | None = None,
        registry: ApiProviderRegistry | None = None,
    ) -> ModelsConfig:
        clean_name = model_name.strip() if isinstance(model_name, str) else ""
        if not clean_name:
            raise ValueError("目标模型名称不能为空。")

        cfg_dir_norm = normalize_unfollowed_path(config_dir)
        reject_symlink(cfg_dir_norm, "用户配置目录")
        reject_symlink(cfg_dir_norm / "models.dsl", "模型配置文件 models.dsl")
        reject_symlink(cfg_dir_norm / "models.json", "模型配置文件 models.json")

        existing_cfg = self.load_models_config(cfg_dir_norm)
        if existing_cfg is None:
            raise LookupError("当前尚未配置任何模型，请先完成模型配置。")

        target_alias = clean_name
        if target_alias not in existing_cfg.models:
            matched = self._match_preset(clean_name)
            preset_id = str(matched.get("id") or "").strip() if matched is not None else ""
            if preset_id and preset_id in existing_cfg.models:
                target_alias = preset_id
            else:
                available = "、".join(sorted(existing_cfg.models))
                raise LookupError(f"未找到已配置模型 {clean_name!r}（当前可用：{available}）。")

        target_profile = existing_cfg.get_profile(target_alias)
        if not target_profile.resolve_api_key(env):
            raise ValueError(f"模型 {target_alias!r} 未配置可用 API Key，无法切换。")
        if registry is not None:
            registry.resolve(target_profile.api)

        compiled_dict = _models_config_to_compiled_dict(existing_cfg)
        compiled_dict["default"] = target_alias
        return self._write_models_config_atomic(cfg_dir_norm, compiled_dict)

    # 按预设 ID、别名或默认模型名查找已加载编译插件暴露的厂商预设
    def _match_preset(self, raw_name: str) -> dict[str, object] | None:
        key = raw_name.strip().lower()
        if not key:
            return None
        for preset in self.model_presets():
            raw_aliases = preset.get("aliases")
            aliases = (
                {str(a).strip().lower() for a in raw_aliases if str(a).strip()}
                if isinstance(raw_aliases, (list, tuple))
                else set()
            )
            preset_id = str(preset.get("id") or "").strip().lower()
            default_model = str(preset.get("default_model") or "").strip().lower()
            if key in {preset_id, default_model} - {""} or key in aliases:
                return preset
        return None

    # 合并内建翻译器注册表与当前插件主板注册的 Slot 4 翻译器；若传入专属 http_client 则为内建翻译器绑定可随应用确定性关闭的连接池
    def build_provider_registry(
        self,
        *,
        http_client: AsyncProviderHttpClient | None = None,
    ) -> ApiProviderRegistry:
        registry = default_registry().copy()
        if http_client is not None:
            builtin_pairs = (
                ("openai-completions", OpenAICompletionsProvider),
                ("openai-reasoning", OpenAIReasoningProvider),
                ("anthropic-messages", AnthropicMessagesProvider),
                ("google-generative-ai", GoogleGenAIProvider),
            )
            available = set(registry.available())
            for api_key, builtin_cls in builtin_pairs:
                if api_key not in available:
                    continue
                existing = registry.resolve(api_key)
                if (
                    isinstance(existing, builtin_cls)
                    and type(existing) is builtin_cls
                    and existing.http_client is None
                    and existing.post_stream is None
                ):
                    registry.register(builtin_cls(http_client=http_client))
        for provider in self.plugin_manager.providers.values():
            registry.register(provider)
        return registry

    # 基于预编译或即时读取的 ModelsConfig、内置预设或环境变量统一构造 ModelInvoker
    def build_llm(
        self,
        config_dir: Path | None = None,
        *,
        model_name: str | None = None,
        env: Mapping[str, str] | None = None,
        models_cfg: ModelsConfig | None = None,
        registry: ApiProviderRegistry | None = None,
    ) -> ModelInvoker:
        clean_name = (model_name or "").strip() or None
        source_env = os.environ if env is None else env
        active_registry = registry if registry is not None else self.build_provider_registry()
        resolved_cfg = models_cfg if models_cfg is not None else self.load_models_config(config_dir)
        if resolved_cfg is not None:
            target = clean_name
            if target is not None and target not in resolved_cfg.models:
                preset = self._match_preset(target)
                preset_id = str(preset.get("id") or "").strip() if preset is not None else ""
                if preset_id and preset_id in resolved_cfg.models:
                    target = preset_id
            return from_model_profile(
                resolved_cfg.get_profile(target),
                env=source_env,
                registry=active_registry,
            )
        if clean_name is None:
            return from_env(source_env, registry=active_registry)
        merged = dict(source_env)
        preset = self._match_preset(clean_name)
        if preset is not None:
            merged["LLM_API"] = str(preset.get("api") or "openai-completions")
            merged["LLM_MODEL"] = str(preset.get("default_model") or clean_name)
            if not merged.get("LLM_BASE_URL", "").strip() and preset.get("base_url"):
                merged["LLM_BASE_URL"] = str(preset["base_url"])
            if preset.get("needs_key") is False and not merged.get("LLM_API_KEY", "").strip():
                merged["LLM_API_KEY"] = str(preset.get("id") or "local")
            if not merged.get("LLM_CONTEXT_WINDOW", "").strip() and preset.get("context_window"):
                merged["LLM_CONTEXT_WINDOW"] = str(preset["context_window"])
        else:
            merged["LLM_MODEL"] = clean_name
        return from_env(merged, registry=active_registry)

    # 按「显式参数 > ModelsConfig.roles[role] > 环境变量 env_var > 复用 fallback_llm」构造命名角色模型
    def _build_role_llm(
        self,
        config_dir: Path | None = None,
        *,
        role: str,
        env_var: str,
        fallback_llm: ModelInvoker,
        model_name: str | None = None,
        env: Mapping[str, str] | None = None,
        models_cfg: ModelsConfig | None = None,
        registry: ApiProviderRegistry | None = None,
    ) -> ModelInvoker:
        clean_name = (model_name or "").strip() or None
        source_env = os.environ if env is None else env
        resolved_cfg = models_cfg if models_cfg is not None else self.load_models_config(config_dir)
        if clean_name is not None:
            return self.build_llm(
                config_dir,
                model_name=clean_name,
                env=source_env,
                models_cfg=resolved_cfg,
                registry=registry,
            )
        if resolved_cfg is not None:
            role_target = resolved_cfg.roles.get(role)
            if role_target:
                return from_model_profile(
                    resolved_cfg.get_profile(role_target),
                    env=source_env,
                    registry=registry if registry is not None else self.build_provider_registry(),
                )
            return fallback_llm
        env_val = str(source_env.get(env_var) or "").strip()
        if env_val:
            return self.build_llm(
                config_dir,
                model_name=env_val,
                env=source_env,
                models_cfg=None,
                registry=registry,
            )
        return fallback_llm

    # 按「显式参数 > ModelsConfig.roles['consolidator'] > 环境变量 LLM_CONSOLIDATOR_MODEL > 复用 fallback_llm」构造后台沉淀模型
    def build_consolidator_llm(
        self,
        config_dir: Path | None = None,
        *,
        fallback_llm: ModelInvoker,
        model_name: str | None = None,
        env: Mapping[str, str] | None = None,
        models_cfg: ModelsConfig | None = None,
        registry: ApiProviderRegistry | None = None,
    ) -> ModelInvoker:
        return self._build_role_llm(
            config_dir,
            role="consolidator",
            env_var="LLM_CONSOLIDATOR_MODEL",
            fallback_llm=fallback_llm,
            model_name=model_name,
            env=env,
            models_cfg=models_cfg,
            registry=registry,
        )

    # 按「显式参数 > ModelsConfig.roles['watch'] > 环境变量 LLM_WATCH_MODEL > 复用 fallback_llm（默认沉淀模型）」构造值班模型
    def build_watch_llm(
        self,
        config_dir: Path | None = None,
        *,
        fallback_llm: ModelInvoker,
        model_name: str | None = None,
        env: Mapping[str, str] | None = None,
        models_cfg: ModelsConfig | None = None,
        registry: ApiProviderRegistry | None = None,
    ) -> ModelInvoker:
        return self._build_role_llm(
            config_dir,
            role="watch",
            env_var="LLM_WATCH_MODEL",
            fallback_llm=fallback_llm,
            model_name=model_name,
            env=env,
            models_cfg=models_cfg,
            registry=registry,
        )

    # 根据 retrieval 配置或显式名称实例化对应的检索插件；未启用或设为 linear 时返回 None
    def build_retriever(self, override_name: str | None = None) -> RetrieverProtocol | None:
        raw_name = override_name if override_name is not None else self.retrieval.get("plugin")
        plugin_name = str(raw_name or "").strip()
        if not plugin_name or plugin_name == "linear":
            return None
        registry = self.plugin_manager.retrievers
        if plugin_name not in registry:
            available = "、".join(sorted(registry)) or "（无）"
            raise ValueError(f"未找到检索插件 {plugin_name!r}，当前已加载：{available}")
        return registry[plugin_name](dict(self.retrieval))

    # 统一将所有 ToolsetProvider（内置 / 插件 / 命令）按同一套绑定汇入单个 ToolRegistry 并按需激活
    def build_registry(
        self,
        *,
        providers: Iterable[ToolsetProvider] = (),
        data_root: Path | None = None,
        tool_context: Mapping[str, object] | None = None,
    ) -> ToolRegistry:
        allowed = (
            [
                *self.enabled_tools,
                *(spec.tool_name for spec in self.commands),
            ]
            if self.restrict_tools
            else None
        )
        registry = ToolRegistry(allowed_names=allowed)
        build_ctx = _build_plugin_bindings(
            project_root=self.project_root,
            config_path=self.config_path,
            raw_config=self.raw_config,
            data_root=data_root,
            tool_context=tool_context,
        )
        for provider in providers:
            registry.register_provider(provider, context=build_ctx)
        registry.register_provider(self.plugin_manager, context=build_ctx)
        registry.register_provider(CommandToolsetProvider(self.commands), context=build_ctx)
        return registry
