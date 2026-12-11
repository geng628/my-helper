"""WebChannel 首页、健康探针、登录鉴权、运行态状态、记忆概览、模型配置与会话刷新路由模块。"""
from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path

from starlette.requests import Request
from starlette.responses import HTMLResponse, Response

from personal_assistant.assistant.channels.web_privacy import (
    WebPrivacySanitizer,
    _extract_secret_for_redact,
    _redact_error_with_tokens,
)
from personal_assistant.assistant.channels.web_security import (
    WebSecurityBoundary,
    _opt_float,
    _opt_str,
    json_response,
    read_json_or_error,
)
from personal_assistant.assistant.events import StateChanged
from personal_assistant.assistant.runtime import AssistantRuntime
from personal_assistant.assistant.web_auth import (
    format_clear_cookie_header,
    format_set_cookie_header,
)

__all__ = ["WebAdminRoutes"]

_STATIC_ASSET_SPECS: Mapping[str, tuple[str, str]] = {
    "css": (".css", "text/css; charset=utf-8"),
    "js": (".js", "text/javascript; charset=utf-8"),
}
_STATIC_FORBIDDEN_RAW_TOKENS: tuple[str, ...] = ("..", "%2e", "\\", "%5c", "%00", "\x00", "%2f")


# 首页、静态资源、鉴权、运行态状态、长期记忆与模型管理 HTTP 路由处理器集合
class WebAdminRoutes:
    # 绑定运行时、安全边界、跨通道隐私净化器、前端 HTML 壳文本与受限静态资源根目录
    def __init__(
        self,
        *,
        runtime: AssistantRuntime,
        boundary: WebSecurityBoundary,
        privacy: WebPrivacySanitizer,
        ui_html: str,
        ui_static_dir: Path | None = None,
    ) -> None:
        self._runtime = runtime
        self._app = runtime.app
        self._boundary = boundary
        self._privacy = privacy
        self._ui_html = ui_html
        self._ui_static_dir = ui_static_dir

    # 返回零构建原生静态目录前端 HTML 壳（禁止长期缓存以防与新版 CSS/JS 错位）
    async def handle_index(self, request: Request) -> Response:
        del request
        return HTMLResponse(content=self._ui_html, status_code=200, headers={"Cache-Control": "no-cache"})

    # 提供只读免鉴权静态资源（仅放行 scripts/web_ui 下 css/*.css 与 js/*.js，防穿越/软链逃逸/MIME 嗅探）
    async def handle_static(self, request: Request) -> Response:
        if self._ui_static_dir is None:
            return json_response(404, {"error": "静态资源不存在。"})
        raw_path = request.scope.get("raw_path")
        if isinstance(raw_path, (bytes, bytearray)) and raw_path:
            raw_lower = raw_path.decode("latin-1").lower()
            if not raw_lower.startswith("/static/") or any(tok in raw_lower for tok in _STATIC_FORBIDDEN_RAW_TOKENS):
                return json_response(404, {"error": "静态资源不存在。"})
        asset_path = str(request.path_params.get("asset_path") or "")
        if any(tok in asset_path.lower() for tok in _STATIC_FORBIDDEN_RAW_TOKENS):
            return json_response(404, {"error": "静态资源不存在。"})
        parts = asset_path.split("/")
        if len(parts) != 2:
            return json_response(404, {"error": "静态资源不存在。"})
        subdir, filename = parts
        spec = _STATIC_ASSET_SPECS.get(subdir)
        if spec is None:
            return json_response(404, {"error": "静态资源不存在。"})
        ext, content_type = spec
        if not filename or filename.startswith(".") or len(filename) <= len(ext) or not filename.endswith(ext):
            return json_response(404, {"error": "静态资源不存在。"})
        try:
            root = self._ui_static_dir.resolve(strict=True)
        except OSError:
            return json_response(404, {"error": "静态资源不存在。"})
        subdir_path = root / subdir
        candidate = subdir_path / filename
        if subdir_path.is_symlink() or candidate.is_symlink():
            return json_response(404, {"error": "静态资源不存在。"})
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return json_response(404, {"error": "静态资源不存在。"})
        if not resolved.is_relative_to(root):
            return json_response(404, {"error": "静态资源不存在。"})
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(resolved, flags)
        except OSError:
            return json_response(404, {"error": "静态资源不存在。"})
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return json_response(404, {"error": "静态资源不存在。"})
            with os.fdopen(fd, "rb") as fp:
                fd = -1
                payload = fp.read()
        except OSError:
            return json_response(404, {"error": "静态资源不存在。"})
        finally:
            if fd >= 0:
                os.close(fd)
        return Response(
            content=payload,
            status_code=200,
            media_type=None,
            headers={
                "Content-Type": content_type,
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-cache",
            },
        )

    # 免认证健康检查接口（供容器 HEALTHCHECK 与本地探针使用，不暴露任何用户数据）
    async def handle_health(self, request: Request) -> Response:
        del request
        return json_response(200, {"status": "ok"})

    # 免认证鉴权状态探针：失败关闭透传损坏鉴权存储 500，正常仅返回布尔状态
    async def handle_auth_status(self, request: Request) -> Response:
        try:
            authenticated = self._boundary.is_authenticated(request)
        except ValueError as exc:
            safe_err = self._runtime.bus.redactor.redact_text(str(exc))
            return json_response(500, {"error": f"鉴权存储异常：{safe_err}"})
        return json_response(
            200,
            {"auth_required": self._boundary.auth_required, "authenticated": authenticated},
        )

    # 一次性登录票据兑换 HttpOnly HMAC 会话 Cookie（单次有效、防重放与损坏存储 500）
    async def handle_auth_ticket(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        auth_store = self._boundary.auth_store
        if auth_store is None:
            return json_response(401, {"error": "当前服务未启用一次性登录票据。"})
        raw_ticket = body.get("ticket")
        if not isinstance(raw_ticket, str) or not raw_ticket.strip():
            return json_response(401, {"error": "登录票据无效或为空。"})
        try:
            session_token = auth_store.redeem_ticket(raw_ticket)
        except ValueError as exc:
            safe_err = self._runtime.bus.redactor.redact_text(str(exc))
            return json_response(500, {"error": f"鉴权存储异常：{safe_err}"})
        if session_token is None:
            return json_response(401, {"error": "登录链接无效、已过期或已被使用，请重新生成。"})
        return json_response(
            200,
            {"ok": True},
            extra_headers={
                "Set-Cookie": format_set_cookie_header(
                    session_token, max_age=auth_store.session_ttl_seconds
                )
            },
        )

    # 退出登录并下发 Max-Age=0 清除会话 Cookie
    async def handle_auth_logout(self, request: Request) -> Response:
        _, err_resp = await read_json_or_error(request)
        if err_resp is not None:
            return err_resp
        return json_response(
            200,
            {"ok": True},
            extra_headers={"Set-Cookie": format_clear_cookie_header()},
        )

    # 组装并净化统一的运行态状态快照（合并 AssistantApp 状态、运行时周期服务与值班策略实时态）
    async def _build_status_payload(self) -> dict[str, object]:
        raw_status = await self._app.status()
        watchman_snap = self._runtime.watchman_status_snapshot()
        raw_status["runtime"] = {
            "running": self._runtime.is_running,
            "scheduler_running": self._runtime.scheduler_service.is_running,
            "watchman_running": bool(watchman_snap["running"]),
            "idle_consolidator_running": bool(
                self._runtime.idle_consolidator_loop and self._runtime.idle_consolidator_loop.is_running
            ),
            "channels_count": len(self._runtime.channels.list_channels()),
        }
        raw_status["watchman"] = watchman_snap
        return self._privacy.sanitize_status_payload(raw_status)

    # 返回系统异步运行态脱敏状态摘要（严防外部会话 ID 与凭据泄漏）
    async def handle_status(self, request: Request) -> Response:
        del request
        return json_response(200, await self._build_status_payload())

    # 返回长期记忆索引、规则与最近事实概览
    async def handle_memory(self, request: Request) -> Response:
        del request
        return json_response(200, {"overview": self._app.memory_overview()})

    # 返回内置模型厂商预设与脱敏配置视图（叠加总线 SecretRedactor 纵深兜底防明文密钥外泄）
    async def handle_models(self, request: Request) -> Response:
        del request
        redacted = self._runtime.bus.redactor.redact_value(self._app.models_overview())
        return json_response(200, redacted if isinstance(redacted, Mapping) else {})

    # 零代码生成或无损更新并热加载模型配置，同时广播 models 失效事件供其他标签页同步
    async def handle_models_setup(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        raw_key_for_redact = _extract_secret_for_redact(body, "api_key")
        try:
            configured = self._app.configure_model(
                preset=_opt_str(body, "preset") or "",
                api_key=_opt_str(body, "api_key") or "",
                model=_opt_str(body, "model") or "",
                base_url=_opt_str(body, "base_url") or "",
                name=_opt_str(body, "name") or "",
            )
        except ValueError as exc:
            return json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_key_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                StateChanged(scope="models", detail=str(configured.get("default") or "setup"))
            )
        safe_configured = self._runtime.bus.redactor.redact_value(configured)
        return json_response(
            200,
            {
                "ok": True,
                "configured": safe_configured if isinstance(safe_configured, Mapping) else configured,
                "status": await self._build_status_payload(),
            },
        )

    # POST /api/models/switch：受鉴权保护的一键热切换已配置默认模型，无损持久化全部模型与角色槽位并广播 models 刷新
    async def handle_models_switch(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        redactor = self._runtime.bus.redactor.redact_text
        raw_model = body.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            return json_response(400, {"error": "model 必须是非空字符串。"})
        target_model = raw_model.strip()

        try:
            configured = self._app.switch_model(target_model)
        except LookupError as exc:
            return json_response(404, {"error": redactor(str(exc))})
        except ValueError as exc:
            return json_response(400, {"error": redactor(str(exc))})

        active_default = str(configured.get("default") or target_model)
        if not self._runtime.bus.closed:
            await self._runtime.bus.publish(
                StateChanged(scope="models", detail=f"switch:{active_default}")
            )
        safe_configured = self._runtime.bus.redactor.redact_value(configured)
        return json_response(
            200,
            {
                "ok": True,
                "default": active_default,
                "configured": safe_configured if isinstance(safe_configured, Mapping) else configured,
                "status": await self._build_status_payload(),
            },
        )

    # 纯异步非侵入测试模型连通性（零写盘、全链路脱敏）
    async def handle_models_test(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        raw_key_for_redact = _extract_secret_for_redact(body, "api_key")
        try:
            timeout_opt = _opt_float(body, "timeout")
            result = await self._app.test_model_connection(
                preset=_opt_str(body, "preset") or "",
                api_key=_opt_str(body, "api_key") or "",
                model=_opt_str(body, "model") or "",
                base_url=_opt_str(body, "base_url") or "",
                name=_opt_str(body, "name") or "",
                timeout=timeout_opt if timeout_opt is not None else 15.0,
            )
        except ValueError as exc:
            return json_response(
                400,
                {
                    "error": _redact_error_with_tokens(
                        str(exc),
                        raw_key_for_redact,
                        extra_redactor=self._runtime.bus.redactor.redact_text,
                    )
                },
            )
        return json_response(200, result)

    # POST /api/refresh：重置指定本地会话的系统提示词冻结缓存与压缩降级状态
    async def handle_refresh(self, request: Request) -> Response:
        body, err_resp = await read_json_or_error(request)
        if err_resp is not None or body is None:
            return err_resp if err_resp is not None else json_response(400, {"error": "无效请求体。"})

        chat_id = str(body.get("chat_id") or "web").strip() or "web"
        if not self._boundary.owns(chat_id):
            return json_response(403, {"error": f"拒绝刷新非本地网页会话：{chat_id!r}"})
        await self._app.reset_session_prompt(chat_id)
        return json_response(200, {"ok": True, "chat_id": chat_id})

    # 未知路由统一返回 404 JSON 错误
    async def handle_not_found(self, request: Request) -> Response:
        return json_response(404, {"error": f"未知接口：{request.url.path}"})
