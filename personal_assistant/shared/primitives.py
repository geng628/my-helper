"""零内部依赖基础原语：仓库根目录、北京时间/日期解析、参数校验、原子写盘与 .env 加载。"""
from __future__ import annotations

import math
import os
import select
import tempfile
import time
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_CN_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

__all__ = [
    "REPO_ROOT",
    "SHANGHAI_TZ",
    "atomic_write_text",
    "ensure_private_dir",
    "format_date_with_weekday",
    "is_sandbox_shell_enabled",
    "load_dotenv",
    "normalize_unfollowed_path",
    "now_shanghai",
    "parse_iso_date",
    "reject_symlink",
    "require_non_negative_float",
    "require_positive_int",
    "supports_nonreaping_wait",
    "today_shanghai",
    "wait_process_exit_without_reaping",
]


# 获取当前北京时间（Asia/Shanghai 带时区 datetime）
def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ)


# 获取当前北京时间自然日日期
def today_shanghai() -> date:
    return datetime.now(SHANGHAI_TZ).date()


# 安全解析可选日期对象或 YYYY-MM-DD 字符串，非法或空值返回 None
def parse_iso_date(raw: object) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    candidate = text[:10] if len(text) > 10 and text[10] in {"T", " "} else text
    try:
        return date.fromisoformat(candidate)
    except ValueError:
        return None


# 严格校验参数为正整数（>= 1 且拒绝布尔值）
def require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} 必须是正整数。")
    return value


# 严格校验参数为非负有限浮点数（>= 0 且拒绝布尔值、NaN 与 Inf）
def require_non_negative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须是非负有限数字。")
    return float(value)


# 规范化绝对路径父级但绝不解引用末段路径（用于保留末段符号链接身份以供安全校验）
def normalize_unfollowed_path(raw: Path | str) -> Path:
    expanded = Path(os.path.abspath(Path(raw)))
    if expanded.parent == expanded:
        return expanded
    return expanded.parent.resolve(strict=False) / expanded.name


# 拒绝符号链接（先于 exists/is_file 检测，同时拦截有效与悬空软链），防止凭据读写逃逸
def reject_symlink(path: Path, label: str = "路径") -> None:
    if path.is_symlink():
        raise ValueError(f"{label}不能是符号链接：{path}")


# 确保私密配置目录存在、非符号链接且权限收紧为仅属主可读写执行（默认 0700）
def ensure_private_dir(directory: Path, *, mode: int = 0o700, label: str = "配置目录") -> Path:
    target = normalize_unfollowed_path(directory)
    reject_symlink(target, label)
    if target.exists() and not target.is_dir():
        raise ValueError(f"{label}不是有效目录：{target}")
    target.mkdir(parents=True, exist_ok=True)
    reject_symlink(target, label)
    os.chmod(target, mode)
    return target


# 通过同目录 .tmp- 临时文件与 os.replace 原子落盘 UTF-8 文本（可选在写内容前通过 fchmod 设置权限如 0o600）
def atomic_write_text(target: Path, content: str, *, mode: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            if mode is not None and hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), mode)
            handle.write(content)
        if mode is not None and not hasattr(os, "fchmod"):
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        if mode is not None:
            os.chmod(target, mode)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# 将日期格式化为带中文星期与时区的统一展示文本（如 2026-11-16（星期一，北京时间））
def format_date_with_weekday(day: date) -> str:
    return f"{day.isoformat()}（{_CN_WEEKDAYS[day.weekday()]}，北京时间）"


# 判断当前是否启用容器沙箱完整 Shell 模式（显式 shell_cfg.sandbox_shell 优先，缺省读 MY_HELPER_SANDBOX_SHELL）
def is_sandbox_shell_enabled(
    shell_cfg: Mapping[str, object] | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    if isinstance(shell_cfg, Mapping) and "sandbox_shell" in shell_cfg:
        raw_cfg = shell_cfg["sandbox_shell"]
        if isinstance(raw_cfg, bool):
            return raw_cfg
    source = os.environ if env is None else env
    return str(source.get("MY_HELPER_SANDBOX_SHELL") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


# 判断当前平台是否支持不回收 PID 的进程退出等待（Linux waitid WNOWAIT 或 BSD/macOS kqueue KQ_FILTER_PROC）
def supports_nonreaping_wait() -> bool:
    has_waitid = hasattr(os, "waitid") and hasattr(os, "WNOWAIT") and hasattr(os, "WNOHANG")
    has_kqueue = (
        hasattr(select, "kqueue")
        and hasattr(select, "KQ_FILTER_PROC")
        and hasattr(select, "KQ_NOTE_EXIT")
    )
    return has_waitid or has_kqueue


# 在不回收目标子进程 PID 的前提下等待其退出（保持 PID 钉在进程表内以安全执行 killpg，杜绝 PID 复用竞态）
def wait_process_exit_without_reaping(pid: int, *, timeout: float | None = None) -> bool:
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT") and hasattr(os, "WNOHANG"):
        if timeout is None:
            while True:
                try:
                    os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
                    return True
                except InterruptedError:
                    continue
                except ChildProcessError:
                    return True
                except OSError:
                    return False
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
            except InterruptedError:
                continue
            except ChildProcessError:
                return True
            except OSError:
                return False
            if info is not None:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(0.01, remaining))

    if (
        hasattr(select, "kqueue")
        and hasattr(select, "KQ_FILTER_PROC")
        and hasattr(select, "KQ_NOTE_EXIT")
    ):
        kq = select.kqueue()
        try:
            ev = select.kevent(
                pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
            while True:
                wait_s = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    events = kq.control([ev], 1, wait_s)
                except InterruptedError:
                    continue
                except ProcessLookupError:
                    return True
                except OSError:
                    return False
                return bool(events)
        finally:
            kq.close()

    if timeout is not None and timeout > 0.0:
        time.sleep(timeout)
    return False


# 读取本地 .env 文件（默认仓库根目录 .env）并将未设置的 KEY=VALUE 注入当前进程环境变量
def load_dotenv(dotenv_path: Path | None = None) -> None:
    target = dotenv_path if dotenv_path is not None else (REPO_ROOT / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)
