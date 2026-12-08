"""中英双语文本分词、轻量词干归一化与检索阈值校验底座（零内部依赖）。"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_SYMBOL_TERM_RE = re.compile(r"(?<![a-z0-9])[a-z][a-z0-9]*(?:\+{2}|#)(?![a-z0-9])")
_HYPHEN_TERM_RE = re.compile(r"(?<![a-z0-9])[a-z0-9]+(?:-[a-z0-9]+)+(?![a-z0-9])")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

# 高频英文功能词/疑问词停用表，避免长对话检索被 what/did/the 等噪声淹没
EN_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "all", "also", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
        "done", "down", "during", "each", "else", "few", "for", "from", "further",
        "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
        "just", "may", "me", "might", "more", "most", "must", "my", "myself", "no",
        "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our",
        "ours", "out", "over", "own", "s", "same", "shall", "she", "should", "so",
        "some", "such", "t", "than", "that", "the", "their", "theirs", "them", "then",
        "there", "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "whom", "whose", "why", "will", "with", "would", "you", "your",
        "yours", "tell", "like", "know", "think", "really", "actually", "still",
    }
)

# 常见英文不规则动词与名词复数词形还原映射，提升英文多会话与技术笔记召回
EN_IRREGULAR_LEMMAS: dict[str, str] = {
    "went": "go",
    "gone": "go",
    "bought": "buy",
    "ran": "run",
    "made": "make",
    "gave": "give",
    "given": "give",
    "took": "take",
    "taken": "take",
    "saw": "see",
    "seen": "see",
    "told": "tell",
    "found": "find",
    "won": "win",
    "met": "meet",
    "wrote": "write",
    "written": "write",
    "ate": "eat",
    "eaten": "eat",
    "drove": "drive",
    "driven": "drive",
    "spoke": "speak",
    "spoken": "speak",
    "chose": "choose",
    "chosen": "choose",
    "built": "build",
    "sent": "send",
    "spent": "spend",
    "left": "leave",
    "kept": "keep",
    "felt": "feel",
    "heard": "hear",
    "held": "hold",
    "read": "read",
    "taught": "teach",
    "caught": "catch",
    "brought": "bring",
    "thought": "think",
    "fought": "fight",
    "sought": "seek",
    "began": "begin",
    "begun": "begin",
    "drank": "drink",
    "drunk": "drink",
    "sang": "sing",
    "sung": "sing",
    "swam": "swim",
    "swum": "swim",
    "flew": "fly",
    "flown": "fly",
    "grew": "grow",
    "grown": "grow",
    "knew": "know",
    "known": "know",
    "drew": "draw",
    "drawn": "draw",
    "threw": "throw",
    "thrown": "throw",
    "wore": "wear",
    "worn": "wear",
    "broke": "break",
    "broken": "break",
    "stole": "steal",
    "stolen": "steal",
    "fell": "fall",
    "fallen": "fall",
    "forgot": "forget",
    "forgotten": "forget",
    "got": "get",
    "gotten": "get",
    "sat": "sit",
    "stood": "stand",
    "understood": "understand",
    "paid": "pay",
    "said": "say",
    "sold": "sell",
    "slept": "sleep",
    "lost": "lose",
    "came": "come",
    "became": "become",
    "rode": "ride",
    "ridden": "ride",
    "hid": "hide",
    "hidden": "hide",
    "rose": "rise",
    "risen": "rise",
    "shook": "shake",
    "shaken": "shake",
    "woke": "wake",
    "woken": "wake",
    "froze": "freeze",
    "frozen": "freeze",
    "hung": "hang",
    "dug": "dig",
    "stuck": "stick",
    "struck": "strike",
    "fed": "feed",
    "led": "lead",
    "dealt": "deal",
    "meant": "mean",
    "lent": "lend",
    "bent": "bend",
    "shot": "shoot",
    "children": "child",
    "people": "person",
    "women": "woman",
    "men": "man",
    "feet": "foot",
    "teeth": "tooth",
    "mice": "mouse",
    "geese": "goose",
}

_EN_VOWELS = frozenset("aeiou")

# 中文疑问词/连接虚词切分正则（用于查询侧去噪与双侧轻度虚词切分）
_CJK_QUERY_NOISE_RE = re.compile(
    r"(?:有什么|是什么|是多少|为什么|怎么样|是怎么|怎么|怎样|如何|哪些|哪里|哪个|哪天|哪一|"
    r"什么|是否|能否|可以|请问|一下|以及|或者|还是|但是|如果|的话|之后|之前|里面|有关|关于|"
    r"的|了|吗|呢|啊|吧|和|与|及)"
)
_CJK_DOC_PARTICLE_RE = re.compile(r"[的了吗呢啊吧]")


# 判断英文词指定下标字符是否为辅音（y 位于词首或元音后按辅音处理，遵循 Porter 音节判定）
def _is_en_consonant(word: str, index: int) -> bool:
    ch = word[index]
    if ch in _EN_VOWELS:
        return False
    if ch == "y":
        return index == 0 or not _is_en_consonant(word, index - 1)
    return True


# 计算英文词干的 Porter 音节度量 m（VC 切换次数），用于区分短 CVCe 词与多音节哑音 e 词
def _en_stem_measure(stem: str) -> int:
    measure = 0
    in_vowel = False
    for idx in range(len(stem)):
        if _is_en_consonant(stem, idx):
            if in_vowel:
                measure += 1
                in_vowel = False
        else:
            in_vowel = True
    return measure


# 判断英文词干是否包含至少一个元音（防止 string/spring 等无元音前缀被误切 -ing/-ed）
def _has_en_vowel(stem: str) -> bool:
    return any(not _is_en_consonant(stem, idx) for idx in range(len(stem)))


# 判断英文词干是否以短 CVC 音节收尾（排除末尾 w/x/y），用于还原 hope/note/live 等词尾哑音 e
def _ends_en_cvc(stem: str) -> bool:
    length = len(stem)
    if length < 3:
        return False
    return (
        _is_en_consonant(stem, length - 1)
        and not _is_en_consonant(stem, length - 2)
        and _is_en_consonant(stem, length - 3)
        and stem[-1] not in {"w", "x", "y"}
    )


# 剥离 -ed/-ing 后按 Porter Step 1b 规则还原双辅音与短 CVC 哑音 e（防止 hoped/hopped、noted/not、used/us 撞词）
def _restore_en_inflected_stem(stem: str) -> str:
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in {"s", "l", "z"}:
        return stem[:-1]
    if stem.endswith(("at", "bl", "iz")) or (_en_stem_measure(stem) == 1 and _ends_en_cvc(stem)) or stem == "us":
        return stem + "e"
    return stem


# 对单个英文词执行零依赖轻量词干与词形归一化（保护 <=3 字母缩写及 macos/nodejs 等专有词尾，统一哑音 e 与规则后缀）
def _normalize_en_word(word: str) -> str:
    if word in EN_IRREGULAR_LEMMAS:
        word = EN_IRREGULAR_LEMMAS[word]
    else:
        # 长度 <=3 的词天然保护 js/ts/rs/go 等短标识与缩写，纯数字直接透传
        if len(word) <= 3 or word.isdigit():
            return word
        # 1. 复数与第三人称单数（不再误豁免 4+ 字母 -ts/-rs 常规复数如 projects/users，仍保护 macos/nodejs/redis 等）
        if word.endswith("ies") and len(word) >= 5:
            word = word[:-3] + "y"
        elif word.endswith(("ches", "shes", "xes", "zes", "sses")) and len(word) >= 6:
            word = word[:-2]
        elif word.endswith("s") and not word.endswith(("ss", "us", "is", "os", "as", "js")):
            word = word[:-1]

        # 2. 规则过去式与现在分词（校验词干含元音并保护 speed/need/proceed 等 -eed 原形词不落入 -ed 分支）
        if word.endswith("ied") and len(word) >= 5:
            word = word[:-3] + "y"
        elif word.endswith("eed"):
            if word in {"agreed", "freed"} or (len(word) >= 6 and word.endswith(("teed", "reed"))):
                word = word[:-1]
        elif word.endswith("ing") and len(word) >= 5:
            stem = word[:-3]
            if _has_en_vowel(stem):
                word = _restore_en_inflected_stem(stem)
        elif word.endswith("ed") and len(word) >= 4:
            stem = word[:-2]
            if _has_en_vowel(stem):
                word = _restore_en_inflected_stem(stem)

        # 3. 通用拉丁派生后缀归一化（如 organization/organize、creation/create、adoption/adopt、injury/injure）
        if word.endswith("ization") and len(word) >= 10:
            word = word[:-5]
        elif word.endswith("ation") and len(word) >= 8 and word not in {"station", "ration"}:
            word = word[:-3]
        elif word.endswith(("ction", "ption")) and len(word) >= 7:
            word = word[:-3]
        elif word.endswith(("ury", "iry")) and len(word) >= 6:
            word = word[:-1]

    # 4. 统一裁剪多音节与非 CVC 词尾哑音 e（Porter Step 5a）：使 practice/practiced、create/created、choose/choosing 归同词干
    if len(word) >= 4 and word.endswith("e") and not word.endswith(("ee", "ye", "oe", "ie")):
        stem = word[:-1]
        if _en_stem_measure(stem) > 1 or (_en_stem_measure(stem) == 1 and not _ends_en_cvc(stem)):
            word = stem
    return word


# 对中英文混合文本做统一分词：英文去停用词+词干归一化，中文按虚词切段并提取双字 bigram
def tokenize_text(text: str, *, for_query: bool = False) -> list[str]:
    lowered = text.lower()
    tokens: list[str] = []

    for word in _ASCII_WORD_RE.findall(lowered):
        if len(word) < 2 and not word.isdigit():
            continue
        if word in EN_STOPWORDS:
            continue
        norm = _normalize_en_word(word)
        if norm in EN_STOPWORDS:
            continue
        tokens.append(norm)

    for sym_term in _SYMBOL_TERM_RE.findall(lowered):
        tokens.append(sym_term.replace("+", "_plus").replace("#", "_sharp"))

    for hyphen_term in _HYPHEN_TERM_RE.findall(lowered):
        parts = hyphen_term.split("-")
        if len(parts) <= 3 and any(len(part) == 1 and part.isalpha() for part in parts):
            tokens.append("_".join(parts))

    splitter = _CJK_QUERY_NOISE_RE if for_query else _CJK_DOC_PARTICLE_RE
    for run in _CJK_RUN_RE.findall(lowered):
        for seg in splitter.split(run):
            if len(seg) >= 2:
                for idx in range(len(seg) - 1):
                    tokens.append(seg[idx : idx + 2])
            elif len(seg) == 1 and not for_query:
                tokens.append(seg)

    # 兜底：若查询全部由停用词或单字构成，保留原始有效字符防止空查询报错
    if for_query and not tokens:
        for word in _ASCII_WORD_RE.findall(lowered):
            if word:
                tokens.append(word)
        for run in _CJK_RUN_RE.findall(lowered):
            if len(run) >= 2:
                for idx in range(len(run) - 1):
                    tokens.append(run[idx : idx + 2])
            elif run:
                tokens.append(run)
    return tokens


# 校验检索词覆盖率（[0, 1]）与 BM25 下限（>= 0）数值范围，严格拒绝布尔值与非有限浮点
def validate_retrieval_thresholds(min_term_coverage: float, min_bm25_score: float) -> tuple[float, float]:
    if isinstance(min_term_coverage, bool) or isinstance(min_bm25_score, bool):
        raise ValueError("retrieval 阈值参数不能为布尔值。")
    if (
        not isinstance(min_term_coverage, (int, float))
        or not math.isfinite(min_term_coverage)
        or not (0.0 <= min_term_coverage <= 1.0)
    ):
        raise ValueError("retrieval.min_term_coverage 必须在 [0, 1] 之间。")
    if (
        not isinstance(min_bm25_score, (int, float))
        or not math.isfinite(min_bm25_score)
        or min_bm25_score < 0.0
    ):
        raise ValueError("retrieval.min_bm25_score 必须 >= 0。")
    return float(min_term_coverage), float(min_bm25_score)


# 从检索配置映射解析并校验 (min_term_coverage, min_bm25_score) 阈值二元组
def parse_retrieval_thresholds(
    raw: Mapping[str, object] | None,
    *,
    default_coverage: float = 0.22,
    default_min_bm25: float = 0.1,
) -> tuple[float, float]:
    cfg = raw or {}
    raw_cov = cfg.get("min_term_coverage", default_coverage)
    raw_bm25 = cfg.get("min_bm25_score", default_min_bm25)
    if isinstance(raw_cov, bool) or isinstance(raw_bm25, bool):
        raise ValueError("retrieval 阈值参数不能为布尔值。")
    if raw_cov is not None and not isinstance(raw_cov, (int, float, str)):
        raise TypeError("retrieval.min_term_coverage 必须是数字。")
    if raw_bm25 is not None and not isinstance(raw_bm25, (int, float, str)):
        raise TypeError("retrieval.min_bm25_score 必须是数字。")
    coverage = default_coverage if raw_cov is None else float(raw_cov)
    min_bm25 = default_min_bm25 if raw_bm25 is None else float(raw_bm25)
    return validate_retrieval_thresholds(coverage, min_bm25)
