import asyncio
import json
import ssl
import stat
from contextlib import asynccontextmanager
from email.message import EmailMessage

import pytest

from personal_assistant.assistant.channels.feishu_config import FeishuStoredConfig
from tests._harness import shanghai_dt

OWNER = FeishuStoredConfig(app_id="cli_example", app_secret="fixture", allowed_open_id="ou_person")
DAY = shanghai_dt(2026, 12, 29, 11)
CODE = "abcdefghijklmnop"


@asynccontextmanager
async def mailbox(monkeypatch, messages, *, validity=8):
    """以真实 TCP 转录测试 IMAP 行协议，TLS 策略在转入回环前断言。"""
    calls = []
    current = {"validity": validity, "reject": False}
    connect = asyncio.open_connection

    async def serve(reader, writer):
        writer.write(b"* OK ready\r\n")
        try:
            while raw := await reader.readline():
                tag, cmd = raw.decode().strip().split(" ", 1)
                calls.append(cmd)
                end = "OK"
                if cmd.startswith("LOGIN "):
                    if current["reject"]:
                        end = "NO " + CODE
                elif cmd == "EXAMINE INBOX":
                    writer.write(f"* OK [UIDVALIDITY {current['validity']}] stable\r\n* OK [UIDNEXT {max(messages, default=0)+1}] next\r\n".encode())
                elif cmd.startswith("UID SEARCH "):
                    low, high = map(int, cmd.split()[-1].split(":"))
                    ids = [str(i) for i,(flags,_) in messages.items() if low<=i<=high and
                           r"\Seen" not in flags and ("FLAGGED" not in cmd or r"\Flagged" in flags)]
                    writer.write(("* SEARCH " + " ".join(ids) + "\r\n").encode())
                elif cmd.startswith("UID FETCH "):
                    mid = int(cmd.split()[2])
                    flags, subject = messages[mid]
                    letter = EmailMessage()
                    letter["From"] = "Alice <alice@example.org>"
                    letter["Subject"] = subject
                    body = letter.as_bytes().replace(b"\n", b"\r\n")
                    if current.get("unsolicited"):
                        writer.write(f"* 3 FETCH (FLAGS ({current['unsolicited']}))\r\n".encode())
                    if "<0.65536>" in cmd:
                        body = body[:65536]
                    writer.write(f"* 1 FETCH (FLAGS ({flags}) BODY[HEADER.FIELDS (FROM SUBJECT)] {{{len(body)}}}\r\n".encode()
                                 + body + f" UID {mid})\r\n".encode())
                elif cmd != "LOGOUT":
                    end = "BAD"
                writer.write(f"{tag} {end} done\r\n".encode())
                await writer.drain()
        finally:
            writer.close()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        async def local(host, port, **kwargs):
            assert (host, port) == ("imap.qq.com", 993)
            assert kwargs["ssl"].check_hostname and kwargs["ssl"].verify_mode == ssl.CERT_REQUIRED
            return await connect("127.0.0.1", server.sockets[0].getsockname()[1])
        monkeypatch.setattr(asyncio, "open_connection", local)
        yield current, calls


async def test_qqmail_new_unread_only_late_star_and_retry(tmp_path, monkeypatch):
    from personal_assistant.assistant.qqmail import QQMail

    messages = {9: (r"\Flagged", "旧信面试")}
    sent = []
    async def deliver(text):
        sent.append(text)
    async with mailbox(monkeypatch, messages) as (_, calls):
        box = QQMail(tmp_path, OWNER, now_fn=lambda: DAY)
        await box.setup("reader@qq.com", CODE)
        assert not sent and calls == [f'LOGIN "reader@qq.com" "{CODE}"', "EXAMINE INBOX", "LOGOUT"]
        messages.update({10: ("", "项目截止日期"), 11: (r"\Flagged", "新星标"),
                         12: (r"\Seen \Flagged", "已读面试"), 13: ("", "普通更新"),
                         14: ("", "请确认时间"), 15: ("", "面试通知")})
        async def failed(text):
            raise OSError("offline")
        with pytest.raises(OSError):
            await box.poll(failed)
        await box.poll(deliver)
        assert len(sent) == 1 and all(x in sent[0] for x in ("项目截止日期", "新星标", "请确认时间", "面试通知", "Alice"))
        assert not any(x in sent[0] for x in ("旧信", "已读", "普通更新"))
        messages[13] = (r"\Flagged", "普通更新")
        restarted = QQMail(tmp_path, OWNER, now_fn=lambda: DAY)
        await restarted.poll(deliver)
        await restarted.poll(deliver)
        assert len(sent) == 2 and "普通更新" in sent[-1] and "新星标" not in sent[-1]
        assert all("BODY.PEEK[HEADER.FIELDS (FROM SUBJECT)]" in x for x in calls if x.startswith("UID FETCH"))
        assert not any(x.startswith(("SELECT", "CLOSE", "EXPUNGE", "UID STORE")) for x in calls)
        config = tmp_path / "config/qqmail.json"
        assert stat.S_IMODE(config.stat().st_mode) == 0o600
        assert "Alice" not in config.read_text() and "普通更新" not in config.read_text()


async def test_qqmail_quiet_rebind_and_uid_reset(tmp_path, monkeypatch):
    from personal_assistant.assistant.qqmail import QQMail, MailError, disable

    messages = {}
    async with mailbox(monkeypatch, messages) as (server, calls):
        box = QQMail(tmp_path, OWNER, now_fn=lambda: DAY)
        await box.setup("reader@qq.com", CODE)
        messages[1] = ("", "请确认")
        path = tmp_path / "config/qqmail.json"
        before = path.read_bytes()
        calls.clear()
        night = QQMail(tmp_path, OWNER, now_fn=lambda: DAY.replace(hour=23))
        await night.poll(pytest.fail)
        other = FeishuStoredConfig(app_id="cli_example", app_secret="fixture", allowed_open_id="ou_other")
        with pytest.raises(MailError):
            await QQMail(tmp_path, other, now_fn=lambda: DAY).poll(pytest.fail)
        assert not calls
        server["validity"] += 1
        with pytest.raises(MailError):
            await box.poll(pytest.fail)
        assert before == path.read_bytes()
        server["reject"] = True
        with pytest.raises(MailError) as err:
            await box.setup("reader@qq.com", CODE)
        assert CODE not in str(err.value) and before == path.read_bytes()
        disable(tmp_path)
        calls.clear()
        await box.poll(pytest.fail)
        assert not calls


async def test_qqmail_activation_and_private_feishu_receipt(tmp_path, monkeypatch):
    from scripts.qqmail import execute
    from personal_assistant.assistant.channels.feishu_config import save_feishu_config
    import httpx

    config = tmp_path / "owner/feishu.json"
    save_feishu_config(config, OWNER)
    sent = []
    ack = {}
    def handle(request):
        if request.url.path.endswith("/internal"):
            return httpx.Response(200, json={"tenant_access_token": "fixture", "code": 0})
        assert request.url.path == "/open-apis/im/v1/messages"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"code": 0, "data": ack})

    messages = {}
    async with mailbox(monkeypatch, messages) as (_, calls):
        async def run(action):
            return await execute(action, tmp_path, config, transport=httpx.MockTransport(handle), now_fn=lambda: DAY)
        monkeypatch.setattr("scripts.qqmail.credentials", lambda: ("reader@qq.com", CODE))
        await run("setup")
        messages[1] = ("", "面试通知")
        await run("check")
        assert not sent and not any("FETCH" in cmd for cmd in calls)
        with pytest.raises(ValueError):
            await run("poll")
        ack["message_id"] = "ok"
        await run("poll")
        await run("poll")
        assert len(sent) == 2
        assert sent[-1]["receive_id"] == OWNER.allowed_open_id and sent[-1]["msg_type"] == "text"
        assert "面试通知" in json.loads(sent[-1]["content"])["text"]
        config.unlink()
        await run("off")
        assert CODE not in (tmp_path / "config/qqmail.json").read_text()


async def test_qqmail_bound_per_notice_and_recheck_after_pause(tmp_path, monkeypatch):
    from personal_assistant.assistant.qqmail import QQMail

    messages = {}
    async with mailbox(monkeypatch, messages):
        box = QQMail(tmp_path, OWNER, now_fn=lambda: DAY)
        await box.setup("reader@qq.com", CODE)
        sent = []
        async def send(text):
            sent.append(text)
        for n in range(1, 8):
            messages[n] = (r"\Flagged", f"简讯{n}")
        assert await box.poll(send) == 5
        assert await box.poll(send) == 2
        assert await box.poll(send) == 0
        assert len(sent) == 2 and sum(s.count("简讯") for s in sent) == 7


@pytest.mark.parametrize(("notice", "subject", "n"), [
    (r"\Seen", "Deadline", 1), (r"\Flagged", "普通简讯", 0),
    ("", "请确认" + "X" * 70000, 1),
])
async def test_qqmail_only_uses_flags_from_requested_header(monkeypatch, tmp_path, notice, subject, n):
    from personal_assistant.assistant.qqmail import QQMail

    messages = {}
    results = []
    async def deliver(text):
        results.append(text)
    async with mailbox(monkeypatch, messages) as (server, _):
        box = QQMail(tmp_path, OWNER, now_fn=lambda: DAY)
        await box.setup("reader@qq.com", CODE)
        messages[1] = ("", subject)
        server["unsolicited"] = notice
        assert await box.poll(deliver) == n
        assert len(results) == n
