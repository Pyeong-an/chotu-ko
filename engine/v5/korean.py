"""Inference-only Korean readings for the existing 52-symbol predictor.

spoken() keeps word and punctuation boundaries. It supplies Hangul spellings
to v3.phrasing.encode, which is responsible for the final phonological pass.
Use sentences() for the original sentence-by-sentence streaming contract.
"""
import re
import unicodedata

import frontend as ft
from v3 import phrasing
from v4 import korean as base


def _alts(words):
    return "|".join(map(re.escape, sorted(words, key=lambda w: (-len(w), w))))


_KOREAN = frozenset("""
년 월 일 시 시간 분 초 개월 주 주일 주년 세기 년도 일간 학년 학기 교시 반 장 절 쪽
세대 세 번지 호 호선 층 번길 동 단지 차 차선 차전 회 회차 인 인분 위 등 등급 기 차례 건
달러 원 엔 유로 만 만원 억 억원 도 도씨 퍼센트 킬로그램 그램 밀리그램 리터 밀리리터
킬로미터 미터 센티미터 밀리미터 제곱미터 세제곱미터 번째 째
""".split())
_NATIVE = frozenset(base._COUNTERS) | {"켤레", "묶음", "사람", "방울", "송이", "단", "마디", "군데"}
_SI = {
    **base._EXTRA_UNITS, "m": "미터", "g": "그램", "l": "리터", "ms": "밀리초",
    "%": "퍼센트", "°c": "도", "°": "도", "°f": "도", "km/h": "킬로미터",
    "m/s": "미터", "kw": "킬로와트", "w": "와트", "v": "볼트", "db": "데시벨",
    "rpm": "알피엠", "cc": "시시", "μm": "마이크로미터", "nm": "나노미터",
    "mmhg": "밀리미터 수은주", "kcal": "킬로칼로리", "cal": "칼로리",
}
_PREFIX = {"km/h": "시속 ", "m/s": "초속 ", "°f": "화씨 "}
_UNIT = "(?:" + _alts(_KOREAN | _NATIVE) + "|(?i:" + _alts(_SI) + ")(?![a-zA-Z]))"
_NUM = r"[+-]?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?"
_PARTICLE = r"(?:(은|는|이|가|을|를|과|와|으로|로)(?=[ .,!?;:]|$))?"
_VALUE = re.compile(rf"({_NUM})(?:([ \t]*)({_UNIT}))?" + _PARTICLE)
_RANGE = re.compile(rf"({_NUM})(?:([ \t]*)({_UNIT}))?[ \t]*[~∼–-][ \t]*({_NUM})(?:([ \t]*)({_UNIT}))?")
_PHONE = re.compile(r"(?<![0-9])(0(?:10|1[16789]|2|[3-6][1-5]|70|80))[-. ]([0-9]{3,4})[-. ]([0-9]{4})(?![0-9])")
_DATE = re.compile(r"(?<![0-9])([0-9]{4})[ \t]*[-/.][ \t]*(0?[1-9]|1[0-2])[ \t]*[-/.][ \t]*(0?[1-9]|[12][0-9]|3[01])(?![0-9])")
_CLOCK = re.compile(r"(?<![0-9])([01]?[0-9]|2[0-3]):([0-5][0-9])(?::([0-5][0-9]))?(?![0-9])" + _PARTICLE)
_TWELVE = r"(0?[1-9]|1[0-2])(?::([0-5][0-9]))?"
_MERIDIEM = re.compile(rf"(?<![a-z0-9])(?:(am|pm)\s*{_TWELVE}|{_TWELVE}\s*(am|pm))(?![a-z0-9:])", re.I)
_PHONE_ZERO = str.maketrans("영", "공")


def _number(value, unit, left="", right=""):
    """Read the numeral only. The following counter or suffix is kept separate."""
    value = value.replace(",", "")
    if "." in value:
        whole, fraction = value.split(".")
        return _number(whole, "") + "점" + ft._digits(fraction)
    if len(value) > 20 or (len(value) > 1 and value[0] == "0" and not unit):
        return ft._digits(value)
    n = int(value)
    if left.endswith("제") or re.search(r"(?:정답|번호|문항|순위|좌석|주소)\s*$", left):
        return ft._sino(n)
    if unit == "월":
        return {6: "유", 10: "시"}.get(n, ft._sino(n))
    if unit.startswith("만") and n == 1:
        return ""
    if unit == "시":
        return base._counter_hour(n)
    if unit == "시간" and n == 24:
        return "이십사"
    if unit == "번째":
        return "첫" if n == 1 else base._count(n)
    if unit == "째":
        return {1: "첫", 2: "둘", 3: "셋", 4: "넷"}.get(n, base._count(n))
    if unit == "대" and 10 <= n <= 90 and n % 10 == 0 and re.match(
            r"\s*(?:초반|중반|후반|남성|여성|청년|직장인|학생|남녀|이상|이하)", right):
        return ft._sino(n)
    if unit == "분":
        # Do not mistake a length of time for an honorific count of people.
        time = re.match(r"(?:간|의|씩|짜리|마다|이?\s*(?:후|전|뒤|안에|내에|이내|동안|지나|걸|남|정도))", right)
        person = (re.match(r"(?:이서|께|이신|이십|이세|이\s*(?:오셨|계시|참석|오시|모이)|을\s*(?:모시|초대))", right)
                  or re.search(r"(?:손님|어른|고객|선생님|승객|성인|부모님)(?:은|이|이신)?\s*$", left))
        return base._count(n) if person and not time else ft._sino(n)
    if unit == "번" and re.match(r"\s*(?:출구|버스|국도|문제|승강장|좌석|창구|정류장|문항|도로|타자)", right):
        return ft._sino(n)
    return base._count(n) if unit in _NATIVE else ft._sino(n)


def _measure(value, gap, unit, left, right):
    unit = unit or ""
    lower = unit.lower()
    sign = value[0] if value[0] in "+-" else ""
    value = value.lstrip("+-")
    prefix = _PREFIX.get(lower, "")
    if prefix and left.rstrip().endswith(prefix.strip()):
        prefix = ""
    if sign == "-":
        temp = lower in ("°c", "°") or (lower == "도" and re.search(r"(?:기온|온도|날씨|섭씨)\S*\s*$", left))
        if not left.rstrip().endswith(("영하", "마이너스")):
            prefix += "영하 " if temp else "마이너스 "
    if sign == "+":
        prefix += "플러스 "
    if unit == "G" and value in ("4", "5", "6"):
        unit = "지"
    else:
        unit = _SI.get(lower, unit)
    num = _number(value, unit, left, right)
    return prefix + num + ((gap or "") if num else "") + unit


def _with_particle(reading, particle):
    """Resolve a complete attached particle using the expanded quantity's coda."""
    if not particle:
        return reading
    final = ft._split(reading[-1])[2]
    if particle in ("으로", "로"):
        return reading + ("으로" if final and final != "ㄹ" else "로")
    pair = next(p for p in ("은는", "이가", "을를", "과와") if particle in p)
    return reading + pair[0 if final else 1]


def _single(m):
    end = m.end() - len(m[4] or "")
    reading = _measure(m[1], m[2], m[3], m.string[max(0, m.start()-20):m.start()], m.string[end:end+20])
    return _with_particle(reading, m[4])


def _range(m):
    a, space_a, ua, b, space_b, ub = m.groups()
    left, right = m.string[max(0, m.start()-20):m.start()], m.string[m.end():m.end()+20]
    start = _measure(a, space_a if ua else space_b, ua or ub, left, right)
    end = _measure(b, space_b, ub or ua, left, right)
    return start + "에서 " + end


def _digits(s):
    return ft._digits(s).translate(_PHONE_ZERO)


def _month_day(month, day):
    return _number(month, "월") + "월 " + _number(day, "일") + "일"


def _ampm(m):
    marker, h, minute = m.groups()[:3] if m[1] else (m[6], m[4], m[5])
    prefix = "오전" if marker.lower() == "am" else "오후"
    return prefix + " " + base._count(int(h)) + "시" + (
        " " + ft._sino(int(minute)) + "분" if minute and int(minute) else "")


def _clock(m):
    result = base._counter_hour(int(m[1])) + "시"
    if int(m[2]):
        result += " " + ft._sino(int(m[2])) + "분"
    if m[3] and int(m[3]):
        result += " " + ft._sino(int(m[3])) + "초"
    return _with_particle(result, m[4])


def _numbers(s):
    # Protect measurements and addresses before a generic range can consume them.
    s = re.sub(r"(?i)(?<=\d)([ \t]*)(km|cm|mm|m)([²³])",
               lambda m: m[1] + ("제곱" if m[3] == "²" else "세제곱") + _SI[m[2].lower()], s)
    s = s.replace("㎡", "제곱미터").replace("㎥", "세제곱미터")
    s = unicodedata.normalize("NFKC", s).replace("−", "-").replace("〜", "~")
    s = _PHONE.sub(lambda m: " ".join(_digits(g) for g in m.groups()), s)
    s = re.sub(r"(?<![0-9])(1[568][0-9]{2})[- ]([0-9]{4})(?![0-9])",
               lambda m: _digits(m[1]) + " " + _digits(m[2]), s)
    s = re.sub(r"(?<![0-9])(01[016789])([0-9]{3,4})([0-9]{4})(?![0-9])",
               lambda m: " ".join(_digits(g) for g in m.groups()), s)
    s = _DATE.sub(lambda m: ft._sino(int(m[1])) + "년 " + _month_day(m[2], m[3]), s)
    s = re.sub(r"(?<![0-9])(0?[1-9]|1[0-2])/(0?[1-9]|[12][0-9]|3[01])(?=까지|부터|\s*(?:오전|오후|[월화수목금토일]요일))",
               lambda m: _month_day(m[1], m[2]), s)
    s = re.sub(r"(?<![0-9])([0-9]{1,4})/([1-9][0-9]{0,3})(?![0-9/])",
               lambda m: ft._sino(int(m[2])) + "분의 " + ft._sino(int(m[1])), s)
    s = _MERIDIEM.sub(_ampm, s)
    s = re.sub(r"([0-9]{1,2}:[0-9]{2})\s*[~∼–-]\s*(?=[0-9]{1,2}:)", r"\1에서 ", s)
    s = _CLOCK.sub(_clock, s)
    s = re.sub(r"([가-힣0-9]+(?:로|길|동|리|번지)\s+)([0-9]{1,5})-([0-9]{1,5})(?![0-9]|개|명|일|분|시|년|번|권|차)",
               lambda m: m[1] + ft._sino(int(m[2])) + "의 " + ft._sino(int(m[3])), s)
    s = re.sub(r"(?<![0-9])([0-9]{1,5})-([0-9]{1,5})(?=번지)",
               lambda m: ft._sino(int(m[1])) + "의 " + ft._sino(int(m[2])), s)
    s = re.sub(r"(?<=[0-9])([년월시분])(?=[0-9])", r"\1 ", s)
    s = re.sub(r"(?<![0-9.])\.([0-9]+)", r"0.\1", s)
    s = re.sub(r"(?<![a-zA-Z])A4(?=\s*(?:용지|사이즈|크기))", "에이포", s)
    s = re.sub(rf"([₩$€])\s*({_NUM})", lambda m: m[2] + {"₩": "원", "$": "달러", "€": "유로"}[m[1]], s)
    s = _RANGE.sub(_range, s)
    return _VALUE.sub(_single, s)


_ACRONYMS = {
    "wi-fi": "와이파이", "wifi": "와이파이", "k-pop": "케이팝",
    "kpop": "케이팝", "usb-c": "유에스비 씨", "sns": "에스엔에스",
    "it": "아이티", "ai": "에이아이", "tv": "티브이", "qr": "큐알",
    "fm": "에프엠", "am": "에이엠", "pm": "피엠", "gps": "지피에스",
}
_LETTERS = {**ft._LETTERS, "Z": "제트"}
_LATIN = re.compile(r"(?<![a-zA-Z])(" + _alts(_ACRONYMS) + r"|[a-zA-Z]+)(?![a-zA-Z])", re.I)
_QUOTES = re.compile(r'''(["'‘’“”「」『』])''')


def _normalize(s):
    s = _numbers(s)
    s = _LATIN.sub(lambda m: _ACRONYMS.get(m[0].lower()) or
                   "".join(_LETTERS[c] for c in m[0].upper()), s)
    s = s.replace("。", ".").replace("、", ",").replace("·", ", ")
    # Preserve quote marks for text-level phrasing. The underlying tokenizer
    # removes them while retaining the punctuation enclosed by the quote.
    pieces = _QUOTES.split(s)
    for i in range(0, len(pieces), 2):
        chunk = pieces[i]
        pieces[i] = (" " if chunk[:1].isspace() else "") + ft.normalize(chunk) + (
            " " if chunk[-1:].isspace() else "")
    return " ".join("".join(pieces).split())


_LEXICAL = {
    "넓적": "넙적", "넓죽": "넙죽", "흙과": "흑과", "흙길": "흑길",
    "흙그릇": "흑그릇", "닭국": "닥국", "닭곰탕": "닥곰탕",
    "앞일": "앞닐", "한입": "한닙", "눈여겨": "눈녀겨", "옛이야기": "옛니야기",
    "물고기": "물꼬기", "손등": "손뜽", "문고리": "문꼬리", "등불": "등뿔",
    "길거리": "길꺼리", "산길": "산낄", "일기장": "일기짱", "일정": "일쩡",
}
_LEX_RE = re.compile(r"(?<![가-힣])(" + _alts(_LEXICAL) + ")")
_SHOES = r"(?:운동화|슬리퍼|샌들|구두|양말|장화|신발|고무신|부츠|덧신)"
_SHOE_REPORT = re.compile(rf"({_SHOES}(?:을|를|도|만)? (?:다시 |먼저 |바꿔 |갈아 )?)신고(?= |[,.!?]|서|도|$)")
_L_END = re.compile(r"([가-힣])(지|지도|지라도|걸요|걸|게요|게)(?=[ .,!?;:\"”’]|$)")


def _ending(m):
    prev, suffix = m.groups()
    if ft._split(prev)[2] != "ㄹ" or prev in "길달잘빨얄멀설":
        return m[0]
    if suffix.startswith("지") and prev not in "할될갈올볼줄을릴":
        return m[0]
    return prev + {"지": "찌", "걸": "껄", "게": "께"}[suffix[0]] + suffix[1:]


def _sounds(s):
    # Only introduce an alternative reading when nearby words identify it.
    s = _SHOE_REPORT.sub(r"\1신꼬", s)
    s = re.sub(r"(?<![가-힣])잠자리(?=에 (?:들|드|누|눕)|가 (?:불편|편안|편하)|를 (?:펴|펼|정리|준비))", "잠짜리", s)
    s = re.sub(r"(?<![가-힣])대가(?=를 (?:치|받|지불|요구|지급)|로 (?:돈|받))", "대까", s)
    s = re.sub(r"(?<![가-힣])고가(?=의 (?:물건|제품|상품|장비|차량|가방|보석))", "고까", s)
    s = re.sub(r"(?<![가-힣])(눈|두눈|머리|줄|실)(을|를)? 감고(?= |[.!?,]|서|$)", r"\1\2 감꼬", s)
    s = re.sub(r"(?<![가-힣])안고(?= |서|[.!?,]|$)", "안꼬", s)
    s = re.sub(r"(?<![가-힣])안다(?= |고|는|면|[.!?,]|$)", "안따", s)
    s = re.sub(r"([가-힣]) 줄 (?=안다|안따|아는|아시|아세요)",
               lambda m: m[1] + " 쭐 " if ft._split(m[1])[2] == "ㄹ" else m[0], s)
    # Isolated particle spellings occur with dictated or mechanically spaced
    # text. Avoid joining 이 and 가, which can be full words on their own.
    s = re.sub(r"(?<=[가-힣]) (에게서|이라서|이란|이라는|이라면|까지는|부터는|으로도|까지|부터)(?=[ .,!?:;]|$)", r"\1", s)
    s = re.sub(r"(?<![가-힣])못 (하|해|했|한|할|함|합)(?=[가-힣 .,!?]|$)",
               lambda m: "모 " + dict(zip("하해했한할함합", "타태탰탄탈탐탑"))[m[1]], s)
    s = re.sub(r"(?<![가-힣])밥 먹", "밤 먹", s)
    s = re.sub(r"(?<![가-힣])몇 (개|곳|권|번|분|살|잔|장|초)(?=[가-힣 .,!?]|$)",
               lambda m: "몇 " + dict(zip("개곳권번분살잔장초", "깨꼿꿘뻔뿐쌀짠짱초"))[m[1]], s)
    s = _LEX_RE.sub(lambda m: _LEXICAL[m[0]], s)
    s = _L_END.sub(_ending, s)
    return base._sounds(s)


_CALL = re.compile(
    r"(^|[.!?][ ]*|[“‘\"])(선생님|어머니|아버지|할머니|할아버지|엄마|아빠|누나|언니|형|오빠|여보|얘들아|저기요|"
    r"이모|삼촌|어머님|아버님|과장님|팀장님|사장님|교수님|선배님|기사님|고객님|친구야) "
    r"(?=(?:잠깐|저기|이거|그거|이것|그것|왜 |어디|언제|무슨|뭐 |뭐해|뭐야|좀 |저도 |저는 |제가 |우리 |얼른 |어서 ))")
_DONE = re.compile(r"(?:니다|어요|아요|해요|돼요|네요|세요|예요|에요|봐요|와요|까요|나요|게요|죠|했다|한다|였다|이다|있다|없다|겠어|하자|^응|^네|^그래|^아니요)$")


def _lines(text):
    result = ""
    for part in re.split(r"(\n+)", text.replace("\r\n", "\n").replace("\r", "\n")):
        if part.startswith("\n"):
            prior = result.rstrip("”’\"'」』 ")
            if prior and prior[-1] not in ".,!?:;" and (len(part) > 1 or _DONE.search(prior)):
                result += "."
            result += " "
        else:
            result += _normalize(part)
    return " ".join(result.split())


def spoken(text: str) -> str:
    """Punctuated Korean suitable for one subsequent phrasing.encode call."""
    s = _sounds(_lines(text))
    s = _CALL.sub(r"\1\2, ", s)
    return re.sub(r"[가-힣 ]+", base._breaths, s)


def sentences(text: str):
    """Period/ellipsis, question and exclamation finish a sentence. Keep commas."""
    ids = phrasing.encode(spoken(text))
    if not any(ft.SPACE < i < phrasing.QUESTION for i in ids):
        raise ValueError("empty")
    seq = [ft.SIL]
    for i in ids[1:]:
        seq.append(i)
        if i in (ft.SIL, phrasing.QUESTION, phrasing.EXCLAMATION):
            if len(seq) > 2:
                yield seq
            seq = [ft.SIL]
    if len(seq) > 1:
        yield seq + [ft.SIL]
