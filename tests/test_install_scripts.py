# 跨平台一键安装脚本（install.sh / install.ps1）的确定性行为与安全契约测试
from __future__ import annotations

import os
import shutil
import socket
import stat
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "install.sh"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
COMPOSE_YAML = REPO_ROOT / "compose.yaml"


# 构造可执行脚本工具文件并返回其路径
def _write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


# 有界轮询等待后台 xdg-open 子进程将预期 URL 写入 stub 日志（消除 Linux CI 竞态）
def _wait_for_log_contains(log_path: Path, expected: str, *, timeout: float = 2.0) -> str:
    deadline = time.monotonic() + timeout
    last_text = ""
    while True:
        if log_path.is_file():
            last_text = log_path.read_text(encoding="utf-8")
            if expected in last_text:
                return last_text
        if time.monotonic() >= deadline:
            return last_text
        time.sleep(0.02)


# 申请一个本机空闲临时端口用于显式端口参数测试
def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# 在隔离目录中创建可控的 stub docker / curl / open 命令集合
def _make_stub_bin(
    tmp_path: Path,
    *,
    existing_status: str = "",
    supports_wait_timeout: bool = True,
    supports_wait_only: bool = False,
    up_fail: bool = False,
    docker_info_fail: str = "",
) -> tuple[Path, Path, Path]:
    stub_dir = tmp_path / "stub_bin"
    stub_dir.mkdir(parents=True, exist_ok=True)
    docker_log = tmp_path / "docker.log"
    open_log = tmp_path / "open.log"

    has_existing = "1" if existing_status else "0"
    docker_script = f"""#!/bin/sh
set -eu
printf '%s\\n' "$*" >> "{docker_log}"
case "$1" in
  info)
    if [ -n "{docker_info_fail}" ]; then
      printf '%s\\n' "{docker_info_fail}" >&2
      exit 1
    fi
    exit 0
    ;;
  inspect)
    if [ -f ".stub_started" ]; then
      printf 'healthy\\n'
      exit 0
    fi
    if [ -n "{existing_status}" ]; then
      printf '%s\\n' "{existing_status}"
      exit 0
    fi
    printf 'starting\\n'
    exit 0
    ;;
  compose)
    shift
    case "$1" in
      version)
        printf 'Docker Compose version v2.29.0\\n'
        exit 0
        ;;
      ps)
        if [ "{has_existing}" = "1" ]; then
          printf 'cid-existing-123\\n'
        elif [ -f ".stub_started" ]; then
          printf 'cid-started-456\\n'
        fi
        exit 0
        ;;
      pull)
        exit 0
        ;;
      up)
        if [ "${{2:-}}" = "--help" ]; then
          if [ "{'1' if supports_wait_timeout else '0'}" = "1" ]; then
            printf '  --wait          Wait for services to be running|healthy\\n'
            printf '  --wait-timeout  Maximum duration to wait\\n'
          elif [ "{'1' if supports_wait_only else '0'}" = "1" ]; then
            printf '  --wait          Wait for services to be running|healthy\\n'
          else
            printf '  -d              Detached mode\\n'
          fi
          exit 0
        fi
        if [ "{'1' if supports_wait_timeout else '0'}" = "0" ]; then
          if printf '%s' "$*" | grep -q -- '--wait-timeout'; then
            printf 'unknown flag: --wait-timeout\\n' >&2
            exit 1
          fi
        fi
        if [ "{'1' if up_fail else '0'}" = "1" ]; then
          printf 'Error response from daemon: port is already allocated\\n' >&2
          exit 1
        fi
        : > ".stub_started"
        exit 0
        ;;
      exec)
        port="${{MY_HELPER_PORT:-8765}}"
        printf 'http://127.0.0.1:%s/#t=TestOneTimeTicket123\\n' "$port"
        exit 0
        ;;
      logs)
        printf 'stub container logs\\n'
        exit 0
        ;;
    esac
    ;;
esac
exit 0
"""
    _write_executable(stub_dir / "docker", docker_script)

    # 离线可控 curl，仅支持从本地源文件路径复制，避免单测访问公网
    curl_script = """#!/bin/sh
set -eu
url=""
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o)
      out="$2"
      shift 2
      ;;
    -*)
      shift
      ;;
    *)
      url="$1"
      shift
      ;;
  esac
done
src="${url#file://}"
cp "$src" "$out"
"""
    _write_executable(stub_dir / "curl", curl_script)

    open_script = f"""#!/bin/sh
printf '%s\\n' "$*" >> "{open_log}"
exit 0
"""
    _write_executable(stub_dir / "open", open_script)
    _write_executable(stub_dir / "xdg-open", open_script)
    return stub_dir, docker_log, open_log


# 构造运行 install.sh 所需的干净环境变量（剥离宿主 SSH/代理干扰）
def _base_env(stub_dir: Path, home_dir: Path) -> dict[str, str]:
    sys_path = os.environ.get("PATH", "/usr/bin:/bin")
    return {
        "HOME": str(home_dir),
        "PATH": f"{stub_dir}:{sys_path}",
        "MY_HELPER_COMPOSE_URL": f"file://{COMPOSE_YAML}",
        "DISPLAY": ":0",
    }


# 校验 install.sh 在 POSIX sh / dash / bash 下均通过语法检查
def test_install_sh_syntax_across_posix_shells() -> None:
    assert INSTALL_SH.is_file()
    shells = ["/bin/sh"]
    for candidate in ("/bin/dash", "/bin/bash"):
        if Path(candidate).is_file():
            shells.append(candidate)
    for shell in shells:
        res = subprocess.run([shell, "-n", str(INSTALL_SH)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{shell} -n 失败：{res.stderr}"


# 验证首次安装在含空格目录中自动避让被占用 8765 端口、下载配置、0600 落盘并打开浏览器
def test_install_sh_first_run_auto_port_and_browser_open(tmp_path: Path) -> None:
    stub_dir, docker_log, open_log = _make_stub_bin(tmp_path)
    install_dir = tmp_path / "my helper space"
    env = _base_env(stub_dir, tmp_path)
    env["MY_HELPER_DIR"] = str(install_dir)
    # 模拟父环境导出空 MY_HELPER_PORT="" 时仍应以脚本计算端口为准
    env["MY_HELPER_PORT"] = ""

    # 若本机 8765 空闲，由测试自己绑定占住，确定性触发自动避让逻辑
    blocker: socket.socket | None = None
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 8765))
        probe.listen(1)
        blocker = probe
    except OSError:
        probe.close()

    try:
        shell = "/bin/dash" if Path("/bin/dash").is_file() else "/bin/sh"
        res = subprocess.run([shell, str(INSTALL_SH)], env=env, capture_output=True, text=True, check=False)
    finally:
        if blocker is not None:
            blocker.close()

    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    compose_path = install_dir / "compose.yaml"
    env_path = install_dir / ".env"
    assert compose_path.is_file()
    assert "my-helper:" in compose_path.read_text(encoding="utf-8")
    assert env_path.is_file()
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600

    env_text = env_path.read_text(encoding="utf-8")
    assert "MY_HELPER_PORT=" in env_text
    chosen_port = int(env_text.strip().split("=", 1)[1])
    assert 8766 <= chosen_port <= 8865

    docker_calls = docker_log.read_text(encoding="utf-8")
    assert "compose pull" in docker_calls
    assert "compose up -d --wait --wait-timeout 90" in docker_calls
    assert "compose exec -T my-helper python scripts/web_chat.py --login-url" in docker_calls

    expected_url = f"http://127.0.0.1:{chosen_port}/#t=TestOneTimeTicket123"
    assert expected_url in res.stdout
    assert expected_url in _wait_for_log_contains(open_log, expected_url)


# 验证真实 curl | sh 管道 stdin 模式与相对路径目录（含 CDPATH 干扰）不产生双倍路径崩溃
def test_install_sh_piped_stdin_and_relative_dir(tmp_path: Path) -> None:
    stub_dir, _, _ = _make_stub_bin(tmp_path)
    free_port = _pick_free_port()
    env = _base_env(stub_dir, tmp_path)
    env["CDPATH"] = str(tmp_path.parent)
    env["MY_HELPER_NO_OPEN"] = "1"

    shell = "/bin/dash" if Path("/bin/dash").is_file() else "/bin/sh"
    res = subprocess.run(
        [shell, "-s", "--", "--dir", "./rel my-helper", "--port", str(free_port)],
        input=INSTALL_SH.read_text(encoding="utf-8"),
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    rel_dir = tmp_path / "rel my-helper"
    assert (rel_dir / "compose.yaml").is_file()
    env_file = rel_dir / ".env"
    assert env_file.is_file()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert f"MY_HELPER_PORT={free_port}" in env_file.read_text(encoding="utf-8")
    assert f"http://127.0.0.1:{free_port}/#t=TestOneTimeTicket123" in res.stdout


# 验证二次运行保留定制 compose.yaml、兼容引号+注释 .env 并保持 0600 凭据权限不降级
def test_install_sh_second_run_preserves_custom_compose_and_env(tmp_path: Path) -> None:
    stub_dir, _, _ = _make_stub_bin(tmp_path, existing_status="healthy")
    install_dir = tmp_path / "existing-deploy"
    install_dir.mkdir()
    custom_compose = "# user custom compose\nservices:\n  my-helper:\n    image: custom\n"
    (install_dir / "compose.yaml").write_text(custom_compose, encoding="utf-8")
    env_file = install_dir / ".env"
    env_file.write_text(
        "# 代理与凭据保留\nHTTP_PROXY=http://127.0.0.1:7890\nexport   MY_HELPER_PORT=\"9123\" # custom port\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)

    env = _base_env(stub_dir, tmp_path)
    env["MY_HELPER_DIR"] = str(install_dir)
    env["MY_HELPER_NO_OPEN"] = "1"

    res = subprocess.run(["/bin/sh", str(INSTALL_SH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert (install_dir / "compose.yaml").read_text(encoding="utf-8") == custom_compose
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "http://127.0.0.1:9123/#t=TestOneTimeTicket123" in res.stdout

    # 显式传入 --refresh-compose 与新端口时，更新 compose.yaml 并原地保留 .env 其他配置与 0600 权限
    new_port = _pick_free_port()
    res2 = subprocess.run(
        ["/bin/sh", str(INSTALL_SH), "--refresh-compose", "--port", str(new_port), "--no-open"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    assert (install_dir / "compose.yaml").read_text(encoding="utf-8") == COMPOSE_YAML.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    env_updated = env_file.read_text(encoding="utf-8")
    assert "HTTP_PROXY=http://127.0.0.1:7890" in env_updated
    assert f"MY_HELPER_PORT={new_port}" in env_updated
    assert "9123" not in env_updated


# 验证容器启动失败时不污染已有 .env 中的端口配置
def test_install_sh_failed_up_does_not_corrupt_existing_env(tmp_path: Path) -> None:
    stub_dir, _, _ = _make_stub_bin(tmp_path, up_fail=True)
    install_dir = tmp_path / "fail-up"
    install_dir.mkdir()
    (install_dir / "compose.yaml").write_text(COMPOSE_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    env_file = install_dir / ".env"
    orig_env = "MY_HELPER_PORT=9100\nHTTP_PROXY=http://127.0.0.1:7890\n"
    env_file.write_text(orig_env, encoding="utf-8")
    env_file.chmod(0o600)

    env = _base_env(stub_dir, tmp_path)
    env["MY_HELPER_DIR"] = str(install_dir)
    env["MY_HELPER_NO_OPEN"] = "1"

    res = subprocess.run(
        ["/bin/sh", str(INSTALL_SH), "--port", "9200"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert env_file.read_text(encoding="utf-8") == orig_env
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600


# 验证 SSH 远程会话不调用浏览器且打印本地端口转发指引
def test_install_sh_ssh_session_prints_tunnel_without_opening_browser(tmp_path: Path) -> None:
    stub_dir, _, open_log = _make_stub_bin(tmp_path, existing_status="healthy")
    install_dir = tmp_path / "ssh-deploy"
    free_port = _pick_free_port()
    env = _base_env(stub_dir, tmp_path)
    env["MY_HELPER_DIR"] = str(install_dir)
    env["MY_HELPER_PORT"] = str(free_port)
    env["SSH_CONNECTION"] = "192.0.2.1 54321 192.0.2.2 22"

    res = subprocess.run(["/bin/sh", str(INSTALL_SH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert not open_log.exists()
    assert f"ssh -N -L 127.0.0.1:{free_port}:127.0.0.1:{free_port}" in res.stdout


# 验证 --login 仅在健康运行时跳过 up，容器 unhealthy 时仍触发启动与健康等待
def test_install_sh_login_only_checks_health_status(tmp_path: Path) -> None:
    # 1) 健康运行中：跳过 pull 与 up
    stub_ok, log_ok, _ = _make_stub_bin(tmp_path / "ok", existing_status="healthy")
    dir_ok = tmp_path / "login-healthy"
    dir_ok.mkdir()
    (dir_ok / "compose.yaml").write_text(COMPOSE_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    env_ok = _base_env(stub_ok, tmp_path)
    env_ok["MY_HELPER_DIR"] = str(dir_ok)
    env_ok["MY_HELPER_NO_OPEN"] = "1"
    res_ok = subprocess.run(["/bin/sh", str(INSTALL_SH), "--login"], env=env_ok, capture_output=True, text=True, check=False)
    assert res_ok.returncode == 0, res_ok.stderr
    calls_ok = log_ok.read_text(encoding="utf-8")
    assert "compose pull" not in calls_ok
    assert "compose up" not in calls_ok

    # 2) unhealthy 时：不得跳过启动恢复流程
    stub_bad, log_bad, _ = _make_stub_bin(tmp_path / "bad", existing_status="unhealthy")
    dir_bad = tmp_path / "login-unhealthy"
    dir_bad.mkdir()
    (dir_bad / "compose.yaml").write_text(COMPOSE_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    env_bad = _base_env(stub_bad, tmp_path)
    env_bad["MY_HELPER_DIR"] = str(dir_bad)
    env_bad["MY_HELPER_NO_OPEN"] = "1"
    res_bad = subprocess.run(["/bin/sh", str(INSTALL_SH), "--login"], env=env_bad, capture_output=True, text=True, check=False)
    assert res_bad.returncode == 0, res_bad.stderr
    calls_bad = log_bad.read_text(encoding="utf-8")
    assert "compose pull" not in calls_bad
    assert "compose up -d --wait --wait-timeout 90" in calls_bad


# 验证仅有 --wait 而无 --wait-timeout 的旧版 Compose 自动回退到健康轮询（不误传 --wait-timeout）
def test_install_sh_fallback_health_poll_when_compose_lacks_wait_timeout(tmp_path: Path) -> None:
    stub_dir, docker_log, _ = _make_stub_bin(tmp_path, supports_wait_timeout=False, supports_wait_only=True)
    install_dir = tmp_path / "legacy-compose"
    free_port = _pick_free_port()
    env = _base_env(stub_dir, tmp_path)
    env["MY_HELPER_DIR"] = str(install_dir)
    env["MY_HELPER_PORT"] = str(free_port)
    env["MY_HELPER_NO_OPEN"] = "1"

    res = subprocess.run(["/bin/sh", str(INSTALL_SH)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    calls = docker_log.read_text(encoding="utf-8")
    assert "--wait-timeout" not in calls
    assert "compose up -d\n" in calls
    assert "inspect --format" in calls


# 验证缺少 Docker、守护进程无权限及非法/超长溢出端口号均明确失败拦截
def test_install_sh_missing_docker_and_invalid_port_fail_loud(tmp_path: Path) -> None:
    # 1) 非法端口（含前导 0、超界、64 位整数溢出与换行注入）全部被拒绝且不落盘
    stub_dir, _, _ = _make_stub_bin(tmp_path)
    install_dir = tmp_path / "bad-port"
    shell = "/bin/dash" if Path("/bin/dash").is_file() else "/bin/sh"
    bad_ports = (
        "0",
        "08765",
        "65536",
        "99999999999999999999999999999",
        "18446744073709551617",
        "abc",
        "8765\nEXTRA=1",
    )
    for bad_port in bad_ports:
        env = _base_env(stub_dir, tmp_path)
        env["MY_HELPER_DIR"] = str(install_dir)
        env["MY_HELPER_PORT"] = bad_port
        res = subprocess.run([shell, str(INSTALL_SH)], env=env, capture_output=True, text=True, check=False)
        assert res.returncode != 0, f"非法端口 {bad_port!r} 应被拒绝"
        assert not (install_dir / ".env").exists()

    # 2) Docker 守护进程权限不足给出明确用户组提示
    perm_dir, _, _ = _make_stub_bin(tmp_path / "perm", docker_info_fail="Got permission denied while trying to connect")
    env_perm = _base_env(perm_dir, tmp_path)
    env_perm["MY_HELPER_DIR"] = str(tmp_path / "perm-deploy")
    res_perm = subprocess.run([shell, str(INSTALL_SH)], env=env_perm, capture_output=True, text=True, check=False)
    assert res_perm.returncode != 0
    assert "docker 组" in res_perm.stderr

    # 3) 缺少 docker 可执行文件时输出官方安装指引
    no_docker_bin = tmp_path / "empty_bin"
    no_docker_bin.mkdir()
    res_nodocker = subprocess.run(
        [shell, str(INSTALL_SH)],
        env={"HOME": str(tmp_path), "PATH": str(no_docker_bin)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_nodocker.returncode != 0
    assert "未检测到 Docker" in res_nodocker.stderr


# 验证 install.ps1 保持纯 ASCII、子作用域隔离及关键安全与语法契约
def test_install_ps1_ascii_and_safety_contracts() -> None:
    assert INSTALL_PS1.is_file()
    raw = INSTALL_PS1.read_bytes()
    # 严禁非 ASCII 字节，避免 Windows PowerShell 5.1 irm | iex 无 BOM 解码乱码或引号截断
    assert all(b < 128 for b in raw), "install.ps1 必须保持纯 ASCII"
    text = raw.decode("ascii")

    assert text.count("{") == text.count("}")
    assert text.count("(") == text.count(")")
    # 子作用域包裹，防止 irm | iex 污染用户交互终端的 StrictMode / ErrorActionPreference
    assert "& {" in text and "} @PSBoundParameters" in text
    assert "(Resolve-Path -LiteralPath $installDir).ProviderPath" in text
    assert "$null -eq $output" in text
    assert "| Out-Host" in text
    assert "'--wait-timeout'" in text
    assert "^[1-9][0-9]{0,4}$" in text
    assert "-UseBasicParsing" in text
    assert "LASTEXITCODE" in text
    assert "SSH_CONNECTION" in text
    assert "preserving your local customizations" in text
    # 绝不执行破坏性清空数据卷命令（提醒文字除外）
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or stripped.startswith("Write-Host"):
            continue
        assert "down -v" not in stripped

    pwsh = shutil.which("pwsh")
    if pwsh:
        parse_cmd = (
            "$errs = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{INSTALL_PS1}', [ref]$null, [ref]$errs); "
            "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
        )
        res = subprocess.run([pwsh, "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr
