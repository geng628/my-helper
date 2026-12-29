# Gmail 重要未读提醒

适合单人、单个 Google 账号、一个已绑定的飞书或 Telegram 私聊。开启后，新收到且同时带有 Gmail 的 `INBOX`、`IMPORTANT` 和 `UNREAD` 标签的邮件才会触发提醒。第一次开启不会推送旧信。也可以用 `/gmail list` 手动查看已有的重要未读邮件。

只申请 [gmail.metadata](https://developers.google.com/workspace/gmail/api/auth/scopes)，读取邮件标识、时间、标签、发件人和主题。没有正文、附件、发信、删除或修改已读状态的权限。邮件头会出现在你选定的即时消息服务中，不会发给模型或写进共享待看、简报、记忆及聊天历史。发件人显示名和主题由来信提供，涉及敏感操作时请在 Gmail 核实。

## 一次性授权

1. 参考 [Google 的 Gmail API 配置指南](https://developers.google.com/workspace/gmail/api/quickstart/python)，在自己的 Google Cloud 项目里开启 Gmail API，配置 Google Auth Platform 的品牌和受众。若选择外部测试，添加自己的邮箱作为测试用户。在 Clients 新建 **Desktop app**，下载客户端 JSON，放在仓库和工作区之外。无需安装示例 SDK。
2. 在有浏览器的电脑上进入项目根目录，执行下面的命令，将路径换成刚下载的文件。若助手使用不同的数据根目录，加 `--data-dir` 指定该目录。

   ```bash
   uv run python scripts/gmail_auth.py "$HOME/Downloads/gmail-desktop.json"
   ```

3. 在同一台电脑的浏览器打开终端显示的链接，选定账户并确认只读邮件元数据授权。脚本仅监听本机随机回环端口，五分钟后超时。终端提示成功后，离线授权写入 `data/config/gmail.json`，目录权限 0700、文件权限 0600。不要把链接、JSON、验证码或令牌发进聊天。重新授权需重新订阅。
4. 启动已绑定的飞书或 Telegram 机器人。默认每 10 分钟巡检，与值班间隔共用设置。独立机器人脚本、Docker 默认启动值班，本机网页托管时需加 `--enable-proactive`。设置 `--watch-interval 0` 会暂停自动检查。在机器人私聊里发 `/gmail on`。

Google 外部测试状态下，该权限的刷新令牌通常 [7 天后过期](https://developers.google.com/identity/protocols/oauth2#expiration)。遇到授权失败请在本机重新授权，再发 `/gmail on`。助手需要能访问 Google OAuth 和 Gmail API。

默认直连 Google。如需代理，请在授权脚本与运行助手的进程中分别设置 `MY_HELPER_GMAIL_PROXY`，例如 `http://127.0.0.1:7890`。仅支持不带账号密码的 HTTP(S) 代理。容器内的回环地址指向容器自身，请使用容器可达的代理地址。此设置不影响其他工具。

### Docker 命名卷

先在浏览器所在的宿主机完成授权。在运行此版本的 Compose 项目目录，使用下列命令通过标准输入把授权写入正在运行的容器。绑定宿主机同一数据目录时可跳过此步。

```bash
docker compose exec -T my-helper python -c 'import json,sys; from pathlib import Path; from personal_assistant.assistant.gmail import save_grant; d=json.load(sys.stdin); save_grant(Path("/app/data"),d["client_id"],d["client_secret"],d["refresh_token"])' < data/config/gmail.json
```

仅运行一个管理该数据目录的助手进程，避免多个实例同时投递。不要将凭据加入镜像或提交到仓库。

## 使用与验收

| 私聊命令 | 作用 |
| --- | --- |
| `/gmail on` | 订阅当前私聊，重复开启保留进度 |
| `/gmail` | 离线查看本机授权文件、当前私聊订阅、值班巡检状态、最近成功巡检时间及本进程最近一次失败原因 |
| `/gmail check` | 主动向 Google 验证授权，未开启订阅时也可使用。只请求账户的历史进度标识，不查看邮件、不推送或修改订阅 |
| `/gmail list` | 显示最多五封重要未读邮件的发件人和主题，保留未读状态 |
| `/gmail off` | 停用提醒并清除该订阅的同步进度，保留本地授权 |

**没有收到提醒时**，先在原私聊发 `/gmail check`。如果授权验证通过但订阅未开启，发 `/gmail on`。如果提示巡检已关闭，把值班间隔设为正数。若巡检未运行，检查机器人服务或网页托管的启动参数。订阅会保留，值班恢复后无需重复开启。

最近成功巡检按北京时间显示，重启后仍可查。没有新信也算巡检成功。手动验证、静默跳过、会话忙碌和投递失败都不会更新这个时间。旧版订阅在首次成功前显示「尚无成功记录」。手动验证成功只能确认 Google 连接和授权，上一轮巡检的报错会在下一轮成功后清除。

要换通道，先从原会话停用。要撤销 Google 访问权限，请在 [Google 账号连接管理](https://myaccount.google.com/connections) 中移除授权，清理各部署的本地授权文件。

验收时可让另一个账号投递一封测试信，在 Gmail 把它标为重要并保留未读。确认 `/gmail list` 能看到，等一次巡检检查推送，下一次巡检不应重复。默认北京时间 23:00–08:00 静默，主会话忙或离线也会延后，恢复时仅提醒仍符合条件的邮件。

[增量同步](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.history/list)只保存游标、订阅标识、时间和邮件 ID。每轮最多核对 25 封候选，单条提醒列出最多五封，其余显示在总数中。历史游标失效时重新核对重要未读集合，排除开启前的来信。最近 1000 个已通知 ID 用于去重。进程内投递成功后写盘失败会尝试补写。若在已送达和写入进度间异常退出，重启后可能重复提醒。
