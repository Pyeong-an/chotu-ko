"""Inference-only Korean reading rules for the 52-token v3 predictor.

spoken() outputs intermediate Hangul spelling. Run phrasing.encode exactly once
afterwards. Do not call pronounce on the intermediate text before encoding it.
No built-in phrase prompts, ASR references or trained data are required.
"""
import re
import unicodedata

import frontend as ft
from v3 import phrasing


def _count(n):
    if 1 <= n < 100:
        return "스무" if n == 20 else ft._TENS[n // 10] + ft._ONES[n % 10]
    return ft._sino(n)


def _counter_hour(hour):
    return _count(hour) if hour <= 12 else ft._sino(hour)


def _clock(m):
    h, minute, sec = m.groups()
    hour = int(h)
    result = [_counter_hour(hour) + "시"]
    if int(minute):
        result.append(ft._sino(int(minute)) + "분")
    if sec and int(sec):
        result.append(ft._sino(int(sec)) + "초")
    return " ".join(result)


def _phone(m):
    return " ".join(ft._digits(part).replace("영", "공") for part in m.groups())


_EXTRA_UNITS = {
    "kg": "킬로그램", "mg": "밀리그램", "ml": "밀리리터", "mm": "밀리미터",
    "cm": "센티미터", "km": "킬로미터", "μg": "마이크로그램", "μl": "마이크로리터",
    "khz": "킬로헤르츠", "mhz": "메가헤르츠", "ghz": "기가헤르츠", "hz": "헤르츠",
    "kb": "킬로바이트", "mb": "메가바이트", "gb": "기가바이트", "tb": "테라바이트",
    "mah": "밀리암페어시", "kwh": "킬로와트시",
}
_METRIC = re.compile(r"(?<=[0-9])[ \t]*(" + "|".join(_EXTRA_UNITS) + r")(?![a-zA-Z/])", re.I)
_COUNTERS = sorted(ft._NATIVE | set(
    "알 팩 컵 통 끼 송이 상자 캔 박스 채 덩이 자루 판 묶음 봉 그루 조각 모금 줄 포"
    .split()), key=lambda x: (-len(x), x))
_QUANTITY = re.compile(
    r"(?<![0-9.,])([0-9]{1,2})(?:[ \t]*[~-][ \t]*([0-9]{1,2}))?[ \t]*("
    + "|".join(_COUNTERS) + r")(?!월|년|국|시|대|품|단|호|분|장소|점|[a-zA-Z])")


def _counter(m):
    a, b, unit = m.groups()
    if unit == "시" and (int(a) > 12 or (b and int(b) > 12)):
        read = ft._sino
    elif unit == "시간" and int(a) == 24 and not b:
        read = ft._sino
    else:
        read = _count
    prefix = read(int(a)) + unit
    if b:
        return prefix + "에서 " + read(int(b)) + unit
    return prefix


def _numbers(text):
    # Keep the square and cubic exponents before NFKC turns them into digits.
    text = re.sub(r"(?<=[0-9])\s*(?:m²|㎡)", "제곱미터", text)
    text = re.sub(r"(?<=[0-9])\s*(?:m³|㎥)", "세제곱미터", text)
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    text = re.sub(r"(?<![0-9])(0(?:10|1[16789]|2|[3-6][1-5]|70))-([0-9]{3,4})-([0-9]{4})(?![0-9])",
                  _phone, text)
    text = re.sub(r"(?<![0-9])([01]?[0-9]|2[0-3]):([0-5][0-9])(?::([0-5][0-9]))?(?![0-9])",
                  _clock, text)
    # Let the base normalizer resolve dates before interpreting numeric ranges.
    text = re.sub(r"(?<![0-9])([0-9]{4})[-/.]([01]?[0-9])[-/.]([0-3]?[0-9])(?![0-9])",
                  lambda m: f"{m[1]}년 {m[2]}월 {m[3]}일", text)
    text = re.sub(r"(?<![0-9])-(\d+(?:\.\d+)?)\s*°[Cc]", r"영하 \1도", text)
    text = _METRIC.sub(lambda m: _EXTRA_UNITS[m[1].lower()], text)
    # Disambiguate Sino-Korean quantities whose unit starts with a counter.
    text = re.sub(r"(?<![0-9.,~-])([0-9]{1,2})\s*(달러|세기|학년|개월|주년|세대|차선|번지|교시|차전)",
                  lambda m: ft._sino(int(m[1])) + m[2], text)
    text = re.sub(r"(?<![0-9.,])([0-9]{1,2})\s*번째",
                  lambda m: ("첫" if int(m[1]) == 1 else _count(int(m[1]))) + "번째", text)
    text = re.sub(r"(?<![0-9.,])([0-9]{1,3})\s*번(?=\s*(?:출구|버스|국도|문제|승강장|좌석|창구))",
                  lambda m: ft._sino(int(m[1])) + "번", text)
    text = re.sub(r"(?<![0-9.,])([0-9]{1,2})\s*분(?=이서|께서|께|이신|이십니)",
                  lambda m: _count(int(m[1])) + "분", text)
    text = re.sub(r"(?<![0-9.,])([0-9]{1,2})\s*시(?=\s*[0-9]+분)",
                  lambda m: _counter_hour(int(m[1])) + "시 ", text)
    return _QUANTITY.sub(_counter, text)


# Minimal spelling substitutions. Leave final consonants available to the next
# pass for particle liaison (e.g. 꽃잎이 -> 꽃닢이 -> 꼰니피, not 꼰니비).
_ROOTS = {
    "색연필": "색년필", "한여름": "한녀름",
    "솜이불": "솜니불", "홑이불": "홑니불", "맨입": "맨닙", "물약": "물냑",
    "알약": "알냑", "담요": "담뇨", "막일": "막닐", "부엌일": "부엌닐",
    "밭일": "밭닐", "집안일": "집안닐", "뒷일": "뒷닐", "볼일": "볼닐",
    "서울역": "서울녁", "식용유": "식용뉴", "값어치": "갑어치", "겉옷": "걷옷",
    "헛웃음": "헏웃음", "맛없": "맏없", "멋없": "먿없",
    "닭고기": "닥고기", "닭갈비": "닥갈비", "닭과": "닥과",
    "길가": "길까", "밤길": "밤낄", "문법": "문뻡", "발달": "발딸",
    "발전": "발쩐", "실수": "실쑤", "실제": "실쩨", "결정": "결쩡",
    "갈등": "갈뜽",
}
_LEX = re.compile(r"(?<![가-힣])(" + "|".join(sorted(_ROOTS, key=len, reverse=True)) + ")")
_LEAF = re.compile(r"(?<=[뭇꽃깻풀솔댓연콩벚잣찻팥쑥])잎")
_REL = re.compile(r"([가-힣]) (수(?= (?:있|없))|거(?=예요|야|죠|지|다|라|든|에요|구나|고요)|것(?=이|은|을|도|만|[ .!?]|$)|줄(?= (?:알|몰)))")


def _tense(m):
    final, word = m.groups()
    if ft._split(final)[2] != "ㄹ":
        return m[0]
    return final + " " + {"수": "쑤", "거": "꺼", "것": "껏", "줄": "쭐"}[word]


def _sounds(text):
    text = _LEAF.sub("닢", text)
    text = _LEX.sub(lambda m: _ROOTS[m[1]], text)
    # Keep normal particles attached if an editor accidentally separated one.
    text = re.sub(r"(?<=[가-힣]) (을|를|은|는|에서|에게|으로)(?=[ .,!?]|$)", r"\1", text)
    text = re.sub(r"(?<![가-힣])몇 시(?=간|쯤|경|에|야|인|까|부|나|로|예|이|라|고|[ .,!?]|$)", "몇 씨", text)
    text = re.sub(r"(?<![가-힣])몇 (명|년|날|달)(?=[가-힣 .,!?]|$)",
                  lambda m: ("면 " + m[1]) if m[1] != "달" else "몇 딸", text)
    text = re.sub(r"(?<![가-힣])못 잊", "몬 닞", text)
    text = re.sub(r"(?<![가-힣])옷 입", "온 닙", text)
    text = re.sub(r"(?<![가-힣])할 일(?=[은을이도만 .!?]|$)", "할 릴", text)
    text = re.sub(r"(?<![가-힣])(것|껏) 같", r"\1 깥", text)
    text = re.sub(r"([할갈볼올될줄낼을])게(요)?(?=[ .,!?]|$)", r"\1께\2", text)
    return _REL.sub(_tense, text)


_LINK = re.compile(r"(?:면서|지만|는데|은데|더니|니까|다면|라면|때문에|다가|도록|하니|보니|해서|어서|아서|하며|으며|하려고|하려면)$")
_NEXT = frozenset("하지만 그러면 그런데 그래도 그리고 그래서 그러니 따라서 다만 한편 반면 결국 그다음 이어서".split())


def _breaths(match):
    """Prefer a clause boundary near the middle. Never break a word."""
    run = match[0]
    words = list(re.finditer("[가-힣]+", run))
    total = sum(len(m[0]) for m in words)
    if total < 27:
        return run
    n = 0
    candidates = []
    for a, b in zip(words, words[1:]):
        n += len(a[0])
        if _LINK.search(a[0]) or b[0] in _NEXT:
            candidates.append((n, a.end()))
    cuts = []
    start = 0
    while total - start >= 27:
        choices = [(n, pos) for n, pos in candidates if start + 11 <= n <= total - 10]
        if not choices:
            break
        goal = min(start + 21, (start + total) / 2)
        start, pos = min(choices, key=lambda pair: abs(pair[0] - goal))
        cuts.append(pos)
    for pos in reversed(cuts):
        run = run[:pos] + "," + run[pos:]
    return run


def spoken(text: str) -> str:
    """Produce Hangul spelling with selective readings and inferred pauses."""
    text = _numbers(text)
    text = re.sub(r"(?<=[요다죠네어까자지])\s*\n\s*(?=[가-힣])", ". ", text)
    text = _sounds(ft.normalize(text))
    return re.sub(r"[가-힣 ]+", _breaths, text)


def sentences(text: str):
    """Yield sentence ID lists using the same vocabulary as v3.phones."""
    ids = phrasing.encode(spoken(text))
    if not any(2 < i < phrasing.QUESTION for i in ids):
        raise ValueError("empty")
    sentence = [ft.SIL]
    for i in ids[1:]:
        sentence.append(i)
        if i in (ft.SIL, phrasing.QUESTION, phrasing.EXCLAMATION):
            if len(sentence) > 2:
                yield sentence
            sentence = [ft.SIL]
    if len(sentence) > 1:
        yield sentence + [ft.SIL]
