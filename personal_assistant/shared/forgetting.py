"""私有的助手读取规则。原始聊天保留给用户，规则文件不再保存一份明文。"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from personal_assistant.shared.primitives import atomic_write_text, reject_symlink

REDACTED = "〔已遗忘〕"
# “记住”和“忘掉”可直接接中文正文，其他汉字前缀可能属于另一个实体。
_START = re.compile(r"(?:(?<!\w)|(?<=记住)|(?<=记下)|(?<=忘掉)|(?<=忘记)|(?<=遗忘)|(?<=从记忆中删除))(?=\S)")


# 同一事实可能同时出现在审计、摘要、原话和索引中，不能只按文件名或批次编号拦截。
class ForgottenFacts:
    # 每个数据根独立加载，不从用户可检索的记忆目录取规则。
    def __init__(self, data_root: Path) -> None:
        self.path = data_root / "state" / "forgotten.json"
        self._rules: dict[int, frozenset[str]] = {}
        self._load()

    # 规则损坏时不能把旧内容默默恢复成可见。
    def _load(self) -> None:
        reject_symlink(self.path.parent)
        reject_symlink(self.path)
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError("遗忘记录损坏")
        parsed = {}
        for size, values in raw.items():
            if (not size.isdecimal() or int(size) <= 0 or not isinstance(values, list)
                    or not values or not all(isinstance(v, str) and len(v) == 64
                                             and all(c in "0123456789abcdef" for c in v) for v in values)):
                raise ValueError("遗忘记录损坏")
            parsed[int(size)] = frozenset(values)
        self._rules = parsed

    # 缓存与快照共享不可变的匹配集合，添加规则时整份替换。
    @property
    def revision(self) -> frozenset[tuple[int, frozenset[str]]]:
        return frozenset(self._rules.items())

    # 用整条事实做指纹，避免抹去其他实体碰巧相同的编号。先持久化再允许更新派生文件。
    def remember_removal(self, fact: str) -> None:
        key = fact.rstrip("。.!！?？").strip()
        if not key or key.isdecimal() or REDACTED in key:
            raise ValueError("遗忘需要完整事实，不能只传数值或占位符")
        self._load()
        rules = dict(self._rules)
        rules[len(key)] = rules.get(len(key), frozenset()) | {hashlib.sha256(key.encode()).hexdigest()}
        atomic_write_text(self.path, json.dumps({k: sorted(v) for k, v in rules.items()}), mode=0o600)
        self._rules = rules

    # 先在未截断的原文中识别完整事实，再分页或生成检索片段。没有规则的用户不扫描文本。
    def mask(self, text: str) -> str:
        rules = self._rules
        if not rules or not text:
            return text
        spans = []
        # 只在完整词边界匹配，避免相同后缀的项目或更长编号被连带遮蔽。
        for hit in _START.finditer(text):
            i = hit.start()
            for length, hashes in rules.items():
                end = i + length
                if end > len(text) or (end < len(text) and (text[end].isalnum() or text[end] == "_")):
                    continue
                if hashlib.sha256(text[i:end].encode()).hexdigest() in hashes:
                    spans.append((i, end))
        if not spans:
            return text
        pieces = []
        cursor = 0
        for i, end in sorted(spans):
            if i >= cursor:
                pieces.extend((text[cursor:i], REDACTED))
            cursor = max(cursor, end)
        return "".join([*pieces, text[cursor:]])
