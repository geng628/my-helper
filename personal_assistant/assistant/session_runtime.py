"""Layer 3 会话运行时管理：维护有界会话级互斥锁表与在途回合协同取消注册表。"""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from personal_assistant.ai import AbortController
from personal_assistant.shared.primitives import require_positive_int

DEFAULT_MAX_SESSION_LOCKS = 256

__all__ = ["DEFAULT_MAX_SESSION_LOCKS", "SessionRuntime"]


# 会话级运行态调度器：确保同会话回合串行互斥、跨会话并行及安全取消与有界锁回收
class SessionRuntime:
    # 初始化有界锁容量上限、会话锁表与在途取消控制器映射
    def __init__(self, max_locks: int = DEFAULT_MAX_SESSION_LOCKS) -> None:
        self._max_locks = require_positive_int(max_locks, "max_locks")
        self._locks_guard = threading.Lock()
        self._locks: dict[str, tuple[threading.Lock, int]] = {}
        self._abort_lock = threading.Lock()
        self._active_aborts: dict[str, AbortController] = {}

    # 淘汰最久未用的空闲会话锁条目，直至锁表规模回落到 max_locks 以内或不存在空闲条目
    def _evict_idle_locked(self) -> None:
        if len(self._locks) <= self._max_locks:
            return
        for idle_id in [k for k, (_, refs) in self._locks.items() if refs == 0]:
            if len(self._locks) <= self._max_locks:
                break
            self._locks.pop(idle_id, None)

    # 获取指定 chat_id 的会话互斥锁：阻塞中断绝不误释放锁，退出前防引用计数下溢并按需淘汰空闲条目
    @contextmanager
    def turn_lock(self, chat_id: str) -> Iterator[None]:
        with self._locks_guard:
            entry = self._locks.pop(chat_id, None)
            lock, refs = entry if entry is not None else (threading.Lock(), 0)
            self._locks[chat_id] = (lock, refs + 1)
            self._evict_idle_locked()
        acquired = False
        try:
            acquired = lock.acquire()
            yield
        finally:
            if acquired:
                lock.release()
            with self._locks_guard:
                current = self._locks.get(chat_id)
                if current is not None and current[0] is lock:
                    if current[1] < 1:
                        raise RuntimeError(f"会话 {chat_id!r} 锁引用计数下溢：{current[1]}")
                    new_refs = current[1] - 1
                    if new_refs == 0 and len(self._locks) > self._max_locks:
                        self._locks.pop(chat_id, None)
                    else:
                        self._locks[chat_id] = (lock, new_refs)
                self._evict_idle_locked()

    # 注册指定会话当前在途回合的取消控制器
    def register_abort(self, chat_id: str, controller: AbortController) -> None:
        with self._abort_lock:
            self._active_aborts[chat_id] = controller

    # 按对象身份精确解绑在途取消控制器，防止旧回合清理误删新回合句柄
    def unregister_abort(self, chat_id: str, controller: AbortController) -> None:
        with self._abort_lock:
            if self._active_aborts.get(chat_id) is controller:
                self._active_aborts.pop(chat_id, None)

    # 主动向指定会话正在执行的回合发送协同取消信号；存在在途回合且首次触发时返回 True
    def abort(self, chat_id: str, reason: str = "用户已取消当前请求") -> bool:
        with self._abort_lock:
            controller = self._active_aborts.get(chat_id)
        if controller is None:
            return False
        return controller.abort(reason)

    # 中止全部在途会话回合，返回本次实际触发取消的回合数
    def abort_all(self, reason: str = "服务正在关闭") -> int:
        with self._abort_lock:
            controllers = list(self._active_aborts.values())
        count = 0
        for controller in controllers:
            if controller.abort(reason):
                count += 1
        return count

    # 返回当前锁表中记录的会话条目数
    def lock_count(self) -> int:
        with self._locks_guard:
            return len(self._locks)

    # 返回指定会话当前的锁引用计数（未登记时返回 0）
    def ref_count(self, chat_id: str) -> int:
        with self._locks_guard:
            entry = self._locks.get(chat_id)
            return entry[1] if entry is not None else 0

    # 判断指定会话当前是否正有回合持有或排队等待会话锁（供后台定时与值班任务优先让位）
    def is_busy(self, chat_id: str) -> bool:
        return self.ref_count(chat_id) > 0

    # 返回当前已登记的在途可取消回合数量
    def active_abort_count(self) -> int:
        with self._abort_lock:
            return len(self._active_aborts)

    # 校验锁表引用计数非负、空闲锁未持有、空闲时规模有界及取消表条目合法等运行时不变式
    def verify_invariants(self) -> None:
        with self._locks_guard:
            total_refs = 0
            has_idle = False
            for cid, (lock, refs) in self._locks.items():
                if not isinstance(cid, str):
                    raise AssertionError(f"会话键类型非法：{cid!r}")
                if not hasattr(lock, "acquire") or not hasattr(lock, "release"):
                    raise AssertionError(f"会话 {cid!r} 锁对象缺少 acquire/release：{lock!r}")
                if isinstance(refs, bool) or not isinstance(refs, int) or refs < 0:
                    raise AssertionError(f"会话 {cid!r} 引用计数非法：{refs!r}")
                if refs == 0:
                    has_idle = True
                    locked_fn = getattr(lock, "locked", None)
                    if callable(locked_fn) and locked_fn():
                        raise AssertionError(f"会话 {cid!r} 引用计数为 0 但底层锁仍处于持有状态")
                total_refs += refs
            if len(self._locks) > self._max_locks and (total_refs == 0 or has_idle):
                raise AssertionError(
                    f"锁表超限且存在未淘汰空闲条目：len={len(self._locks)} max={self._max_locks}"
                )
        with self._abort_lock:
            for cid, controller in self._active_aborts.items():
                if not isinstance(cid, str) or not isinstance(controller, AbortController):
                    raise AssertionError(f"在途取消注册表条目非法：{cid!r} -> {controller!r}")
