#!/bin/sh
# My Helper v2 一键安装、升级与登录脚本（macOS / Linux，严格 POSIX sh）
# 用法：curl -fsSL https://raw.githubusercontent.com/geng628/my-helper/main/install.sh | sh
set -eu

DEFAULT_COMPOSE_URL="https://raw.githubusercontent.com/geng628/my-helper/main/compose.yaml"
DEFAULT_PORT="8765"
MAX_PORT_SCAN="8865"

info() {
  printf '%s\n' "[my-helper] $*"
}

warn() {
  printf '%s\n' "[my-helper] 注意：$*" >&2
}

die() {
  printf '%s\n' "[my-helper] 错误：$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
My Helper v2 一键启动脚本（Docker 只读沙箱版）

用法：
  curl -fsSL https://raw.githubusercontent.com/geng628/my-helper/main/install.sh | sh
  sh install.sh [选项]

选项：
  --dir <路径>         安装目录（默认：~/my-helper，可用 MY_HELPER_DIR 指定）
  --port <端口>        本机监听端口（默认：8765，可用 MY_HELPER_PORT 指定）
  --login              跳过镜像拉取，直接获取新的 10 分钟一次性登录链接
  --no-pull            启动时不拉取最新镜像
  --no-open            仅输出登录链接，不自动打开浏览器
  --refresh-compose    覆盖更新目录内的 compose.yaml（默认保留已有定制）
  -h, --help           显示此帮助信息
EOF
}

validate_port() {
  _vp_val="$1"
  # 限制最多 5 位十进制正整数，杜绝 64 位整数溢出绕过与换行注入
  case "$_vp_val" in
    ''|0*|*[!0-9]*|??????*)
      return 1
      ;;
  esac
  if [ "$_vp_val" -lt 1 ] || [ "$_vp_val" -gt 65535 ]; then
    return 1
  fi
  return 0
}

# 读取 .env 中最后一次声明的 MY_HELPER_PORT（兼容注释、引号后行内注释、多空格 export 与 CRLF）
read_env_port() {
  _rep_file="$1"
  _rep_found=""
  if [ ! -f "$_rep_file" ]; then
    return 0
  fi
  while IFS= read -r _rep_line || [ -n "$_rep_line" ]; do
    _rep_line=$(printf '%s' "$_rep_line" | tr -d '\r')
    _rep_trim=$(printf '%s' "$_rep_line" | sed 's/^[[:space:]]*//')
    case "$_rep_trim" in
      ''|'#'*)
        continue
        ;;
      export[[:space:]]*)
        _rep_trim=$(printf '%s' "${_rep_trim#export}" | sed 's/^[[:space:]]*//')
        ;;
    esac
    case "$_rep_trim" in
      MY_HELPER_PORT=*)
        _rep_val=${_rep_trim#MY_HELPER_PORT=}
        ;;
      *)
        continue
        ;;
    esac
    _rep_val=$(printf '%s' "$_rep_val" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
    case "$_rep_val" in
      \"*)
        if printf '%s\n' "$_rep_val" | grep -Eq '^"[^"]*"([[:space:]]*(#.*)?)?$'; then
          _rep_val=$(printf '%s\n' "$_rep_val" | sed -E 's/^"([^"]*)".*/\1/')
        fi
        ;;
      \'*)
        if printf '%s\n' "$_rep_val" | grep -Eq "^'[^']*'([[:space:]]*(#.*)?)?\$"; then
          _rep_val=$(printf '%s\n' "$_rep_val" | sed -E "s/^'([^']*)'.*/\\1/")
        fi
        ;;
      *)
        _rep_val=$(printf '%s' "$_rep_val" | sed 's/[[:space:]]#.*$//; s/[[:space:]]*$//')
        ;;
    esac
    _rep_found="$_rep_val"
  done < "$_rep_file"
  printf '%s' "$_rep_found"
}

# 原子更新 .env 中的 MY_HELPER_PORT，始终以 0600 权限创建并完整保留其他配置行
upsert_env_port() {
  _uep_file="$1"
  _uep_port="$2"
  _uep_dir=$(dirname -- "$_uep_file")
  _uep_tmp="$_uep_dir/.env.tmp.$$"
  _uep_updated=0

  (umask 077 && : > "$_uep_tmp")
  if [ -f "$_uep_file" ]; then
    while IFS= read -r _uep_line || [ -n "$_uep_line" ]; do
      _uep_clean=$(printf '%s' "$_uep_line" | tr -d '\r')
      _uep_trim=$(printf '%s' "$_uep_clean" | sed 's/^[[:space:]]*//')
      case "$_uep_trim" in
        export[[:space:]]*)
          _uep_trim=$(printf '%s' "${_uep_trim#export}" | sed 's/^[[:space:]]*//')
          ;;
      esac
      case "$_uep_trim" in
        MY_HELPER_PORT=*)
          if [ "$_uep_updated" -eq 0 ]; then
            printf 'MY_HELPER_PORT=%s\n' "$_uep_port" >> "$_uep_tmp"
            _uep_updated=1
          fi
          ;;
        *)
          printf '%s\n' "$_uep_clean" >> "$_uep_tmp"
          ;;
      esac
    done < "$_uep_file"
  fi
  if [ "$_uep_updated" -eq 0 ]; then
    printf 'MY_HELPER_PORT=%s\n' "$_uep_port" >> "$_uep_tmp"
  fi
  mv -- "$_uep_tmp" "$_uep_file"
}

# 检测本机 127.0.0.1:<port> 是否已被占用：0=被占用，1=空闲
is_port_in_use() {
  _ip_port="$1"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$_ip_port" <<'PY'
import socket, sys
port = int(sys.argv[1])
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe.settimeout(0.25)
try:
    if probe.connect_ex(("127.0.0.1", port)) == 0:
        sys.exit(0)
finally:
    probe.close()
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    srv.bind(("127.0.0.1", port))
except OSError:
    sys.exit(0)
finally:
    srv.close()
sys.exit(1)
PY
    return $?
  fi
  # 无 python3 时优先使用 ss（可看到非当前用户如 docker-proxy 的监听），再回退 lsof / nc
  if command -v ss >/dev/null 2>&1; then
    if ss -tln 2>/dev/null | awk -v p=":$_ip_port" '$4 ~ (p "$") { found = 1 } END { exit(found ? 0 : 1) }'; then
      return 0
    fi
    return 1
  fi
  if command -v lsof >/dev/null 2>&1; then
    if lsof -nP -iTCP:"$_ip_port" -sTCP:LISTEN >/dev/null 2>&1; then
      return 0
    fi
    return 1
  fi
  if command -v nc >/dev/null 2>&1; then
    if nc -z 127.0.0.1 "$_ip_port" >/dev/null 2>&1; then
      return 0
    fi
    return 1
  fi
  return 1
}

find_available_port() {
  _fap_port="$1"
  while [ "$_fap_port" -le "$MAX_PORT_SCAN" ]; do
    if ! is_port_in_use "$_fap_port"; then
      printf '%s' "$_fap_port"
      return 0
    fi
    _fap_port=$((_fap_port + 1))
  done
  return 1
}

check_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    _cd_os=$(uname -s 2>/dev/null || printf 'unknown')
    if [ "$_cd_os" = "Darwin" ]; then
      die "未检测到 Docker。请先安装并打开 Docker Desktop：https://docs.docker.com/desktop/setup/install/mac-install/"
    else
      die "未检测到 Docker。请先安装 Docker Engine：https://docs.docker.com/engine/install/"
    fi
  fi

  if ! docker compose version >/dev/null 2>&1; then
    die "当前 Docker 缺少 Compose v2（docker compose）。请更新 Docker Desktop 或安装 docker-compose-plugin。"
  fi

  _cd_err=""
  if ! _cd_err=$(docker info 2>&1 >/dev/null); then
    case "$_cd_err" in
      *[Pp]ermission\ denied*)
        die "当前用户无权访问 Docker 守护进程。请将用户加入 docker 组（sudo usermod -aG docker \"\$USER\" 后重新登录）或使用具权限账号运行。"
        ;;
      *)
        die "Docker 服务尚未启动。请先打开 Docker Desktop（或运行 sudo systemctl start docker）后再试。"
        ;;
    esac
  fi
}

download_compose() {
  _dc_url="$1"
  _dc_dest="$2"
  _dc_dir=$(dirname -- "$_dc_dest")
  _dc_tmp="$_dc_dir/.compose.yaml.tmp.$$"

  if command -v curl >/dev/null 2>&1; then
    if ! curl -fsSL "$_dc_url" -o "$_dc_tmp"; then
      rm -f -- "$_dc_tmp"
      die "下载 compose.yaml 失败：$_dc_url（如网络受限，可设置 MY_HELPER_COMPOSE_URL 指定镜像源）。"
    fi
  elif command -v wget >/dev/null 2>&1; then
    if ! wget -qO "$_dc_tmp" "$_dc_url"; then
      rm -f -- "$_dc_tmp"
      die "下载 compose.yaml 失败：$_dc_url（如网络受限，可设置 MY_HELPER_COMPOSE_URL 指定镜像源）。"
    fi
  else
    die "需要 curl 或 wget 才能下载 compose.yaml。"
  fi

  if [ ! -s "$_dc_tmp" ] || ! grep -q 'my-helper:' "$_dc_tmp"; then
    rm -f -- "$_dc_tmp"
    die "下载到的 compose.yaml 内容无效，请检查网络或下载地址：$_dc_url"
  fi
  mv -- "$_dc_tmp" "$_dc_dest"
}

get_container_ready_status() {
  _gcrs_cid="$1"
  docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$_gcrs_cid" 2>/dev/null || printf 'unknown'
}

wait_for_container_healthy() {
  _wch_cid="$1"
  _wch_elapsed=0
  while [ "$_wch_elapsed" -lt 60 ]; do
    _wch_status=$(get_container_ready_status "$_wch_cid")
    case "$_wch_status" in
      healthy|running)
        return 0
        ;;
      unhealthy|exited|dead)
        return 1
        ;;
    esac
    sleep 1
    _wch_elapsed=$((_wch_elapsed + 1))
  done
  return 1
}

start_and_wait() {
  _saw_wait_ok=0
  # --wait-timeout 自 Compose v2.17 起提供，精确探测防旧版 v2.1~v2.16 报 unknown flag
  if docker compose up --help 2>&1 | grep -q -- '--wait-timeout'; then
    _saw_wait_ok=1
  fi

  if [ "$_saw_wait_ok" -eq 1 ]; then
    if ! docker compose up -d --wait --wait-timeout 90; then
      warn "容器启动或健康检查未通过，最近日志如下："
      docker compose logs --tail=30 my-helper >&2 || true
      die "My Helper 启动失败，请查看上方日志。"
    fi
    return 0
  fi

  if ! docker compose up -d; then
    die "docker compose up -d 执行失败。"
  fi
  _saw_cid=$(docker compose ps -q my-helper | head -n 1)
  if [ -z "$_saw_cid" ] || ! wait_for_container_healthy "$_saw_cid"; then
    warn "容器健康检查超时，最近日志如下："
    docker compose logs --tail=30 my-helper >&2 || true
    die "My Helper 未能在预期时间内就绪，请查看上方日志。"
  fi
}

try_open_browser() {
  _tob_url="$1"
  _tob_port="$2"
  _tob_no_open="$3"

  if [ "$_tob_no_open" = "1" ]; then
    return 0
  fi

  if [ -n "${SSH_CONNECTION:-}" ] || [ -n "${SSH_TTY:-}" ]; then
    info "检测到当前为远程 SSH 会话，请在本机终端建立端口转发后再打开上方链接："
    printf '  ssh -N -L 127.0.0.1:%s:127.0.0.1:%s <你的服务器>\n' "$_tob_port" "$_tob_port"
    return 0
  fi

  _tob_os=$(uname -s 2>/dev/null || printf 'unknown')
  if [ "$_tob_os" = "Darwin" ] && command -v open >/dev/null 2>&1; then
    open "$_tob_url" >/dev/null 2>&1 && info "已自动在默认浏览器打开登录页面。" && return 0
  fi

  if [ -r /proc/version ] && grep -qi 'microsoft' /proc/version 2>/dev/null && command -v cmd.exe >/dev/null 2>&1; then
    cmd.exe /c start "" "$_tob_url" >/dev/null 2>&1 && info "已自动在 Windows 默认浏览器打开登录页面。" && return 0
  fi

  if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
    if command -v xdg-open >/dev/null 2>&1; then
      (xdg-open "$_tob_url" </dev/null >/dev/null 2>&1 &)
      info "已尝试在默认浏览器打开登录页面。"
      return 0
    fi
  fi
  return 0
}

main() {
  INSTALL_DIR="${MY_HELPER_DIR:-$HOME/my-helper}"
  COMPOSE_URL="${MY_HELPER_COMPOSE_URL:-$DEFAULT_COMPOSE_URL}"
  EXPLICIT_PORT="${MY_HELPER_PORT:-}"
  NO_OPEN="${MY_HELPER_NO_OPEN:-0}"
  NO_PULL="${MY_HELPER_NO_PULL:-0}"
  REFRESH_COMPOSE="${MY_HELPER_REFRESH_COMPOSE:-0}"
  LOGIN_ONLY=0

  while [ $# -gt 0 ]; do
    case "$1" in
      --dir)
        [ $# -ge 2 ] || die "--dir 缺少目录路径参数。"
        INSTALL_DIR="$2"
        shift 2
        ;;
      --port)
        [ $# -ge 2 ] || die "--port 缺少端口号参数。"
        EXPLICIT_PORT="$2"
        shift 2
        ;;
      --login)
        LOGIN_ONLY=1
        NO_PULL=1
        shift
        ;;
      --no-pull)
        NO_PULL=1
        shift
        ;;
      --no-open)
        NO_OPEN=1
        shift
        ;;
      --refresh-compose)
        REFRESH_COMPOSE=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "未知参数：$1（运行 --help 查看可用选项）"
        ;;
    esac
  done

  if [ -n "$EXPLICIT_PORT" ]; then
    validate_port "$EXPLICIT_PORT" || die "端口无效：$EXPLICIT_PORT（需为 1~65535 的整数）。"
  fi

  check_docker

  mkdir -p -- "$INSTALL_DIR"
  INSTALL_DIR=$(CDPATH= cd -- "$INSTALL_DIR" && pwd)
  COMPOSE_FILE="$INSTALL_DIR/compose.yaml"
  ENV_FILE="$INSTALL_DIR/.env"

  if [ ! -f "$COMPOSE_FILE" ] || [ "$REFRESH_COMPOSE" = "1" ]; then
    info "正在下载 compose.yaml 到 $INSTALL_DIR ..."
    download_compose "$COMPOSE_URL" "$COMPOSE_FILE"
  else
    info "检测到已有 $COMPOSE_FILE，已保留你的本地配置。"
  fi

  CDPATH= cd -- "$INSTALL_DIR"

  EXISTING_CID=$(docker compose ps -q my-helper 2>/dev/null | head -n 1 || true)
  EXISTING_READY=0
  EXISTING_RUNNING=0
  if [ -n "$EXISTING_CID" ]; then
    EXISTING_STATUS=$(get_container_ready_status "$EXISTING_CID")
    case "$EXISTING_STATUS" in
      healthy|running)
        EXISTING_READY=1
        EXISTING_RUNNING=1
        ;;
      starting|restarting|unhealthy)
        EXISTING_RUNNING=1
        ;;
    esac
  fi

  ENV_PORT=$(read_env_port "$ENV_FILE")
  if [ -n "$ENV_PORT" ]; then
    validate_port "$ENV_PORT" || die "$ENV_FILE 中的 MY_HELPER_PORT 无效：$ENV_PORT（需为 1~65535 的整数）。"
  fi

  ACTIVE_PORT="$DEFAULT_PORT"
  NEED_SAVE_ENV_PORT=0
  AUTO_PORT_MSG=""
  if [ -n "$EXPLICIT_PORT" ]; then
    ACTIVE_PORT="$EXPLICIT_PORT"
    if [ "$ENV_PORT" != "$EXPLICIT_PORT" ]; then
      NEED_SAVE_ENV_PORT=1
    fi
  elif [ -n "$ENV_PORT" ]; then
    ACTIVE_PORT="$ENV_PORT"
  elif [ "$EXISTING_RUNNING" -eq 0 ]; then
    if is_port_in_use "$DEFAULT_PORT"; then
      AUTO_PORT=$(find_available_port $((DEFAULT_PORT + 1))) || die "端口 $DEFAULT_PORT~$MAX_PORT_SCAN 均被占用，请用 MY_HELPER_PORT=<端口> 手动指定。"
      ACTIVE_PORT="$AUTO_PORT"
      NEED_SAVE_ENV_PORT=1
      AUTO_PORT_MSG="本机端口 $DEFAULT_PORT 已被占用，已自动改用 $AUTO_PORT 并写入 $ENV_FILE。"
    fi
  fi

  MY_HELPER_PORT="$ACTIVE_PORT"
  export MY_HELPER_PORT

  if [ "$NO_PULL" != "1" ]; then
    info "正在拉取最新镜像..."
    docker compose pull
  fi

  if [ "$LOGIN_ONLY" -eq 1 ] && [ "$EXISTING_READY" -eq 1 ] && [ -z "$EXPLICIT_PORT" ]; then
    info "检测到服务健康运行中，直接生成新的登录链接..."
  else
    info "正在启动 My Helper 并等待健康就绪..."
    start_and_wait
  fi

  # 仅在容器成功启动就绪后才持久化端口到 .env，避免误传占用端口时污染既有 .env
  if [ "$NEED_SAVE_ENV_PORT" -eq 1 ]; then
    upsert_env_port "$ENV_FILE" "$ACTIVE_PORT"
    if [ -n "$AUTO_PORT_MSG" ]; then
      info "$AUTO_PORT_MSG"
    else
      info "已写入端口配置 MY_HELPER_PORT=$ACTIVE_PORT 到 $ENV_FILE。"
    fi
  fi

  RAW_LOGIN=$(docker compose exec -T my-helper python scripts/web_chat.py --login-url) || die "获取一次性登录链接失败。"
  LOGIN_URL=$(printf '%s\n' "$RAW_LOGIN" | tr -d '\r' | grep -E '^http://127\.0\.0\.1:[0-9]+/' | head -n 1 || true)
  if [ -z "$LOGIN_URL" ]; then
    die "未能从容器输出中解析登录链接：$RAW_LOGIN"
  fi

  URL_PORT=$(printf '%s' "$LOGIN_URL" | sed -E 's|^http://127\.0\.0\.1:([0-9]+)/.*|\1|')
  if validate_port "$URL_PORT"; then
    ACTIVE_PORT="$URL_PORT"
  fi

  printf '\n'
  info "My Helper 已就绪！"
  printf '  一次性登录链接（10 分钟有效，用后即失效）：\n  %s\n\n' "$LOGIN_URL"

  try_open_browser "$LOGIN_URL" "$ACTIVE_PORT" "$NO_OPEN"

  printf '\n'
  info "常用管理（安装目录：$INSTALL_DIR）："
  printf '  升级/重新登录：再次运行同一条安装命令即可（完整保留你的记忆与密钥）\n'
  printf '  停止服务：cd "%s" && docker compose stop\n' "$INSTALL_DIR"
  printf '  提示：请勿运行 docker compose down -v（-v 会清空命名卷内的全部数据）\n'
}

main "$@"
