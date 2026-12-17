"""Lightweight Korean TTS input rules. Only the Python standard library is used."""
import re
import unicodedata

_L = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_V = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_T = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
_FINALS = "ㄱㄴㄷㄹㅁㅂㅇ"
PAD, SIL, SPACE = 0, 1, 2
VOCAB = (["<pad>", "<sil>", "<space>"] +
         ["L" + x for x in _L if x != "ㅇ"] +
         ["V" + x for x in _V] + ["T" + x for x in _FINALS])
_INDEX = {s: i for i, s in enumerate(VOCAB)}


def kind(token_id: int) -> str:
    """The padding mask must be applied separately by the model."""
    if token_id == SPACE:
        return "space"
    if token_id in (PAD, SIL):
        return "sil"
    return {"L": "onset", "V": "vowel", "T": "coda"}[VOCAB[token_id][0]]


_NUM = "영일이삼사오육칠팔구"
_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
_NATIVE = set("시간 시 개 명 살 번 잔 권 마리 장 대 곳 차례 송이 병 달 벌 자루 켤레 가지 봉지 그릇".split())
_UNITS = {
    "kg": "킬로그램", "g": "그램", "mg": "밀리그램", "μg": "마이크로그램",
    "km": "킬로미터", "m": "미터", "cm": "센티미터", "mm": "밀리미터",
    "mL": "밀리리터", "ml": "밀리리터", "L": "리터", "l": "리터",
    "%": "퍼센트", "°C": "도", "°": "도", "kHz": "킬로헤르츠", "Hz": "헤르츠",
    "ms": "밀리초", "km/h": "킬로미터", "m/s": "미터",
}
_PREPOSE = {"km/h": "시속 ", "m/s": "초속 "}
_UNITS.update({x: x for x in _NATIVE | set("원 년 월 일 분 초 개월 도 층 킬로미터 미터 회 세".split())})
_MEASURE = re.compile(
    r"([+-]?)([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.([0-9]+))?"
    r"(?:[ \t]*(" + "|".join(map(re.escape, sorted(_UNITS, key=len, reverse=True))) + r"))?"
)
_LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                    "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 지".split()))


def _digits(s: str) -> str:
    return "".join(_NUM[int(c)] for c in s)


def _sino(n: int) -> str:
    if n == 0:
        return "영"
    groups = []
    for unit in ("", "만", "억", "조", "경"):
        n, part = divmod(n, 10000)
        if part:
            group = ""
            for pos, marker in enumerate(("", "십", "백", "천")):
                part, digit = divmod(part, 10)
                if digit:
                    group = ("" if digit == 1 and pos else _NUM[digit]) + marker + group
            groups.append(("" if group == "일" and unit == "만" else group) + unit)
    return "".join(reversed(groups))


def _quantity(match: re.Match) -> str:
    sign, integer, fraction, unit = match.groups()
    integer = integer.replace(",", "")
    prefix = {"-": "마이너스 ", "+": "플러스 ", "": ""}[sign]
    if len(integer) > 20 or (integer.startswith("0") and len(integer) > 1 and not unit):
        value = _digits(integer)
    else:
        n = int(integer)
        if unit in _NATIVE and 0 < n < 100 and fraction is None:
            value = "스무" if n == 20 else _TENS[n // 10] + _ONES[n % 10]
        elif unit == "월" and n in (6, 10):
            value = "유" if n == 6 else "시"
        else:
            value = _sino(n)
    if fraction is not None:
        value += "점" + _digits(fraction)
    return _PREPOSE.get(unit, "") + prefix + value + (_UNITS[unit] if unit else "")


def _particle(match: re.Match) -> str:
    """Resolve explicitly marked alternatives only, preserving normal transcripts."""
    prev, pair = match.groups()
    end = _split(prev)[2]
    if pair == "(으)로":
        return prev + ("으로" if end and end != "ㄹ" else "로")
    consonant, vowel = {"은(는)": "은는", "이(가)": "이가", "을(를)": "을를",
                        "과(와)": "과와", "(이)가": "이가", "(은)는": "은는",
                        "(을)를": "을를", "(과)와": "과와"}[pair]
    return prev + (consonant if end else vowel)


def normalize(text: str) -> str:
    """Expand simple numbers, times, measurements and letters. Keep punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<![0-9])([0-9]{4})[-/.]([01]?[0-9])[-/.]([0-3]?[0-9])(?![0-9])",
                  lambda m: f"{m[1]}년 {m[2]}월 {m[3]}일", text)
    text = re.sub(r"(?<![0-9])([01]?[0-9]|2[0-3]):([0-5][0-9])(?![0-9])",
                  lambda m: m[1] + "시" + (m[2] + "분" if m[2] != "00" else ""), text)
    text = re.sub(r"(?<=[0-9])[~-](?=[0-9])", "에서 ", text)
    text = _MEASURE.sub(_quantity, text)
    text = re.sub("[a-zA-Z]", lambda m: _LETTERS[m[0].upper()], text)
    text = re.sub(r"([가-힣])(은\(는\)|이\(가\)|을\(를\)|과\(와\)|\(이\)가|\(은\)는|\(을\)를|\(과\)와|\(으\)로)",
                  _particle, text)
    text = re.sub(r"[^가-힣,.!?…:;\s]", " ", text)
    return " ".join(text.split())


def _split(ch: str) -> list[str]:
    lv, t = divmod(ord(ch) - 0xAC00, 28)
    l, v = divmod(lv, 21)
    return [_L[l], _V[v], _T[t]]


def _join(l: str, v: str, t: str) -> str:
    return chr(0xAC00 + (_L.index(l) * 21 + _V.index(v)) * 28 + _T.index(t))


_SPLIT_FINAL = dict(zip("ㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ",
                        "ㄱㅅ ㄴㅈ ㄴㅎ ㄹㄱ ㄹㅁ ㄹㅂ ㄹㅅ ㄹㅌ ㄹㅍ ㄹㅎ ㅂㅅ".split()))
_NEUTRAL = {x: key for key, letters in {
    "ㄱ": "ㄱㄲㅋㄳㄺ", "ㄴ": "ㄴㄵㄶ", "ㄷ": "ㄷㅅㅆㅈㅊㅌㅎ", "ㄹ": "ㄹㄼㄽㄾㅀ",
    "ㅁ": "ㅁㄻ", "ㅂ": "ㅂㅍㅄㄿ", "ㅇ": "ㅇ"}.items() for x in letters}
_ASP = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
_TENSE = dict(zip("ㄱㄷㅂㅅㅈ", "ㄲㄸㅃㅆㅉ"))
_NASAL = dict(zip("ㄱㄷㅂ", "ㅇㄴㅁ"))


def _boundary(c: str, onset: str, vowel: str, prev: str) -> tuple[str, str]:
    """Resolve a syllable boundary within a single spacing unit (eojeol)."""
    if not c:
        return c, onset
    split = _SPLIT_FINAL.get(c)
    left, right = split if split else ("", c)
    if onset == "ㅇ":
        if c == "ㅇ":
            return c, onset
        if right == "ㅎ":
            return "", left or "ㅇ"
        if vowel == "ㅣ" and right in ("ㄷ", "ㅌ"):
            return left, "ㅈ" if right == "ㄷ" else "ㅊ"
        return left, "ㅆ" if left and right == "ㅅ" else right
    if right == "ㅎ":
        if onset in _ASP:
            return left, _ASP[onset]
        if onset == "ㅅ":
            return left, "ㅆ"
        if onset == "ㄴ":
            return ("ㄹ", "ㄹ") if left == "ㄹ" else ("ㄴ", "ㄴ")
    if onset == "ㅎ":
        if right in ("ㅈ", "ㅊ") or (right in ("ㄷ", "ㅌ") and vowel == "ㅣ"):
            return left, "ㅊ"
        if _NEUTRAL[right] in _ASP:
            return left, _ASP[_NEUTRAL[right]]
    if c == "ㄺ" and onset == "ㄱ":
        return "ㄹ", "ㄲ"
    final = "ㅂ" if prev == "밟" else _NEUTRAL[c]
    if (final, onset) in (("ㄴ", "ㄹ"), ("ㄹ", "ㄴ")):
        return "ㄹ", "ㄹ"
    if onset == "ㄹ" and final in "ㄱㄷㅂㅁㅇ":
        onset = "ㄴ"
    if onset in "ㄴㅁ":
        final = _NASAL.get(final, final)
    elif final in "ㄱㄷㅂ" or c in "ㄵㄻㄼㄾ":
        onset = _TENSE.get(onset, onset)
    return final, onset


def _pronounce_word(match: re.Match) -> str:
    word = match[0]
    # Restricted ㄴ insertion, e.g. 십육 → 심뉵. Avoid applying this to all vowels.
    word = re.sub("(?<=[십백천])육", "뉵", word)
    syl = [_split(ch) for ch in word]
    for i, (l, v, t) in enumerate(syl):
        if v == "ㅢ" and (i or l != "ㅇ"):
            poss = (i and word[i] == "의" and i == len(syl) - 1 and
                    not word.endswith(("회의", "주의", "동의", "강의", "정의", "의의", "문의", "논의", "합의")))
            syl[i][1] = "ㅔ" if poss else "ㅣ"
        elif v == "ㅕ" and l in "ㅈㅉㅊ":
            syl[i][1] = "ㅓ"
        if i + 1 < len(syl):
            nxt = syl[i + 1]
            syl[i][2], nxt[0] = _boundary(t, nxt[0], nxt[1], word[i])
        elif t:
            syl[i][2] = _NEUTRAL[t]
    return "".join(_join(*s) for s in syl)


def pronounce(text: str) -> str:
    return re.sub("[가-힣]+", _pronounce_word, normalize(text))


def encode(text: str) -> list[int]:
    """One token per audible onset, vowel, coda and pause, with endpoint SILs."""
    ids = [SIL]
    for ch in pronounce(text):
        if "가" <= ch <= "힣":
            l, v, t = _split(ch)
            if l != "ㅇ":
                ids.append(_INDEX["L" + l])
            ids.append(_INDEX["V" + v])
            if t:
                ids.append(_INDEX["T" + t])
        elif ids[-1] != SIL:
            if ids[-1] == SPACE:
                ids.pop()
            ids.append(SPACE if ch.isspace() else SIL)
    if ids[-1] != SIL:
        ids.append(SIL)
    return ids
