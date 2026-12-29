"""单次 QQ 邮箱巡检。由主机定时器拉起，只经已有飞书机器人出站。"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from personal_assistant.assistant.channels.feishu_client import FeishuClient
from personal_assistant.assistant.channels.feishu_config import load_feishu_config
from personal_assistant.assistant.qqmail import MailError, QQMail, disable
from personal_assistant.shared.primitives import now_shanghai


# 拒绝重定向输入与回显降级，避免凭据被命令历史或自动化日志记录
def credentials() -> tuple[str, str]:
    if not sys.stdin.isatty():
        raise MailError("请在交互终端中执行 setup。")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        account = input("QQ 邮箱地址（含 @qq.com）：").strip().lower()
        code = getpass.getpass("QQ 邮箱客户端授权码（非登录密码，输入不显示）：").strip()
    return account, code


# 复用已启用的飞书私聊白名单，不建立第二条接收入站事件的长连接
async def execute(
    action: str, root: Path, feishu: Path, *, transport: httpx.AsyncBaseTransport | None = None,
    now_fn: Callable[[], datetime] = now_shanghai,
) -> str:
    if action == "off":
        disable(root)
        return "已停用并移除本地 QQ 邮箱授权码。"
    owner = load_feishu_config(feishu)
    if owner is None:
        raise MailError("找不到飞书私聊配置。")
    box = QQMail(root, owner, now_fn=now_fn)
    if action == "setup":
        await box.setup(*credentials())
        return "QQ 邮箱已绑定到当前飞书私聊，从新到邮件开始检查。"
    if action == "check":
        return "QQ 邮箱只读连接成功。" if await box.check() else "尚未启用 QQ 邮箱，请运行 setup。"
    if action != "poll":
        raise MailError("未知操作。")

    # 投递前再次检查绑定，强制纯文本，并要求飞书返回消息 ID 后才推进游标
    async def deliver(text: str) -> None:
        if load_feishu_config(feishu) != owner:
            raise MailError("飞书配置已变化，请重新检查绑定。")
        client = FeishuClient(owner.app_id, owner.app_secret, domain=owner.domain, transport=transport)
        try:
            reply = await client._send_im_message(owner.allowed_open_id, msg_type="text", content_obj={"text": text})
            if reply.get("code") != 0 or not (reply.get("data") or {}).get("message_id"):
                raise MailError("飞书未确认送达，保留当前进度。")
        finally:
            await client.aclose()

    count = await box.poll(deliver)
    return f"已提醒 {count} 封。" if count else "本轮未发送。"


# 日志只输出固定状态，不记录原始异常、协议响应或邮件
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "check", "poll", "off"))
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("MY_HELPER_DATA", "data")))
    parser.add_argument("--feishu-config", type=Path)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    try:
        print(asyncio.run(execute(args.action, root, args.feishu_config or root / "config/feishu.json")))
        return 0
    except MailError as exc:
        print(str(exc), file=sys.stderr)
    except Exception as exc:
        print(f"QQ 邮箱任务失败（{type(exc).__name__}），请检查网络、文件权限及飞书配置。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
