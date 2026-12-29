"""在运行浏览器的机器上为一个 Gmail 账号取得邮件头只读授权。"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import secrets
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from personal_assistant.assistant.gmail import SCOPE, GmailError, exchange, save_grant

_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


# 只显示本机授权入口，不启动指定浏览器或记录回调内容
async def _show(url: str) -> None:
    print("请在本机浏览器打开以下 Google 授权页，五分钟内完成授权。请勿转发链接。", flush=True)
    print(url, flush=True)


# 本机回环回调使用随机端口、一次性 state 和 PKCE，客户端文件不决定网络目的地
async def authorize(
    client_file: Path, root: Path, show: Callable[[str], Awaitable[None]] = _show,
    *, transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    desktop = json.loads(client_file.read_text(encoding="utf-8"))["installed"]
    client_id, secret = desktop["client_id"], desktop["client_secret"]
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    result = asyncio.get_running_loop().create_future()

    # 无效回调不抢占一次性结果，退出时不打印请求行或 Google 返回的错误描述
    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                headers = await reader.readuntil(b"\r\n\r\n")
                method, path, _ = headers.split(b"\r\n", 1)[0].decode("ascii").split()
                parsed = urlsplit(path)
                params = parse_qs(parsed.query)
                valid = (method == "GET" and parsed.path == "/" and params.get("state") == [state]
                         and not result.done() and ("code" in params or "error" in params))
                if valid:
                    result.set_result(params.get("code", [""])[0])
                status = "200 OK" if valid else "400 Bad Request"
                writer.write((f"HTTP/1.1 {status}\r\nConnection: close\r\nCache-Control: no-store\r\n"
                              "Content-Type: text/plain\r\n\r\nReturn to your terminal.").encode())
                await writer.drain()
        except (ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, OSError):
            pass
        finally:
            writer.close()

    async with await asyncio.start_server(receive, "127.0.0.1", 0, limit=16384) as server:
        redirect = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
        params = {"client_id": client_id, "redirect_uri": redirect, "response_type": "code",
                  "access_type": "offline", "prompt": "consent", "scope": SCOPE, "state": state,
                  "code_challenge": challenge, "code_challenge_method": "S256"}
        async with asyncio.timeout(300):
            await show(f"{_AUTH_URL}?{urlencode(params)}")
            code = await result
    if not code:
        raise GmailError("未完成授权。")
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=20) as client:
        data = await exchange(client, {"grant_type": "authorization_code", "client_id": client_id,
                                       "client_secret": secret, "code": code, "redirect_uri": redirect,
                                       "code_verifier": verifier})
    if not data.get("refresh_token"):
        raise GmailError("缺少离线授权，请重新同意授权。")
    save_grant(root, client_id, secret, data["refresh_token"])


# 用户只提供桌面客户端文件路径，凭据不进入命令行参数
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", type=Path, help="Google 桌面应用 OAuth 客户端 JSON 路径")
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("MY_HELPER_DATA", "data")))
    args = parser.parse_args()
    try:
        asyncio.run(authorize(args.client, args.data_dir.resolve()))
    except GmailError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (KeyError, ValueError, TypeError, OSError, httpx.HTTPError):
        print("授权失败，请检查桌面客户端文件、网络、回调和目录权限。", file=sys.stderr)
        return 1
    print("已保存 Gmail 邮件头只读授权。请在机器人私聊中发送 /gmail on 开启提醒。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
