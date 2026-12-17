"""Choose word-final breathing points in a v5.dialogue clause.

d is already speed-adjusted, one duration per token, in 12.5 ms frames.
The caller owns the actual pause. Treat a selected existing pause as a
single boundary, not an additional silence. End-of-clause handling is external.
"""
import math
import re


def _ends(pattern):
    return re.compile("(?:" + pattern + ")$").search


_CLAUSE = _ends("지만|는데도?|은데|한데|더니|길래|[되나르으]니|니까|으므로|느라|하니|보니|면서|다가|자마자|았고|었고|했고|도록|더라도|더라면|다면|으면|하자|되자|리자|한편")
_LINK = _ends("거나|어서|아서|해서|라서|하고|하며|으며|하여|려면|려고|위해|말고|아니라|대신|때문에|나서|면|고")
_CASE = _ends("에서|에서도|에게|한테|부터|까지|에는|동안|으로|보다는|에서는|께서|은|는")
_MOD = _ends("던|하는|되는|있는|없는|라는|다는|려는|오는|가는|보는|우는|키는|리는|내는|드는|같은|좋은|많은|작은|밝은|나온|로운|다운|스러운|가까운|다른|한|될|의")
_STEMS = set("먹 입 씻 받 잡 남 닫 짓 굽 막 익 찾 심 넘 뽑 삼 웃 깎 깔 짧 좁 넓 읽 늙 쉽 깊 얇 얕 맑 붉 걸 놓 검 굵 곧 짙 적 품 싶 높 바쁜 낮 괜찮 작 찍 쓰 사 타 자 듣 보 담".split())
_NOUN = set("집 밥 꽃 옷 책 숲 빛 밤 눈 물 길 일 손 별 점 맛 것 곳 밭 잎 끝 몸 꿈 값".split())
_ORG = re.compile("^(?:대학교?|박물관|센터|미술관|연구원|연구소|자료실|도서관|공원|박람회|병원|위원회|공사|학회|문화원|과학관|초등학교|고등학교|중학교)")
_NEXT = set("그리고 하지만 그런데 그래서 그러나 그러면 그래도 그렇지만 그러므로 따라서 다만 한편 반면 결국 또는 오히려 이제는 게다가 대신 반대로".split())
_PRE = set("이 그 저 어떤 어느 무슨 우리 저희 모든 각 여러 바로 아주 매우 꼭 너무 정말 참 더 덜 좀 또 겨우 다시 안 못 모 별 온 한 새 큰 긴 첫 지난 다음 이번 오는 모든 같은 약 총".split())
_PRE.update("첫째 둘째 셋째 첫번째 두번째 마지막 맨 온갖 각종 매 몇몇".split())
_NUM = re.compile(r"^(?:공|영|일|이|삼|사|오|육|칠|팔|구|십|백|천|만|억|점|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무|스물|서른|마흔|쉰|예순|일흔|여든|아흔)+$")
_UNIT = r"(?:시간|시|분|초|일|월|년|주일|주|개월|명|개|살|번|원|장|권|잔|대|컵|마리|가지|병|달|호|층|동|그램|킬로그램|미터|킬로미터|리터|퍼센트|도|박|째|번째)"
_COUNT = re.compile("^" + _UNIT + "(?:부터|까지|쯤|경|에|에는|씩|만|을|를|이|가|은|는|으로|도|의|과|와|에서)?$")
_NUMUNIT = re.compile(r"^(?:[공영일이삼사오육칠팔구십백천만억점한두세네열]|다섯|여섯|일곱|여덟|아홉|스무|스물|서른|마흔|쉰|예순|일흔|여든|아흔)+" + _UNIT)
_TIME = set("오전 오후 아침 저녁 새벽 밤 낮 영하 영상 약 총".split())
_DAY = _ends("요일|오늘|내일|모레|어제|주말|유월|시월")
_DEPEND = re.compile(r"^(?:수|쑤|줄|쭐|것|껏|거|꺼|뿐|듯|때|동안|중|때문|덕분|탓|만큼|편|뒤|후|전|데|사이|대로|와|과|쪽|앞|옆|위|아래|안|근처|밖|정도|예정|필요)(?:$|이|가|에|을|를|은|는|도|만|부|까|마|예|야|라|죠|지|다|입|고|보다)")
_TITLE = re.compile(r"^(?:씨|님|교수님?|선생님?|부장님?|과장님?|대표님?|박사님?|시장님?|회장님?|특별시|광역시|대학교?|연구소|연구원|도서관|박물관|미술관|센터|공원|광장|학과|초등학교|중학교|고등학교|구청|시청)(?:$|에서|의|이|가|은|는|께|을|를|에|으로|앞)")
_REPORT = re.compile(r"^(?:라고|이라고|라는|이라며|하며|하는|하신|했다|합니|한다|말했|말하|물었|대답|말씀)")
_AUX = re.compile(r"^(?:있|없|계시|싶|않|못하|말아|마세|보자|보시|보면|봤|봐|주시|주세|주실|주었|줘|드리|드릴|달라|해야|하겠|했다|되|돼)")


def _modifier(a):
    if _MOD(a):
        return True
    if len(a) < 2 or a[-1] not in "은는":
        return False
    root = a[:-1]
    # A topic particle following a consonant is 은. With 는 this is usually
    # a verb stem, including unlisted forms like 밟는 and 믿는.
    if a.endswith("는"):
        if (ord(root[-1])-0xac00)%28:return True
        if a.endswith(("어지는","아지는","해지는","쳐지는","여지는","라지는","퍼지는","워지는","뤄지는","려지는","나는","르는","치는","추는","누는","무는","두는","주는")):
            return a not in ("나는","하나는","누나는","모두는","제주는")
    if root in _NOUN:
        return False
    # Complex codas and obstruents before a short -은 form often indicate
    # an attributive verb/adjective. Preserve common nominal topic contrasts.
    coda = (ord(root[-1])-0xac00) % 28
    return (root in _STEMS or (a[-1]=="은" and len(root)==1 and
            coda in (2,3,5,6,7,9,10,11,12,13,14,15,18,22,23,24,25,26,27)))


def _rank(a, b):
    """None forbids a generated pause. Other ranks range from weak to strong."""
    x, y = _NUM.fullmatch(a), _NUM.fullmatch(b)
    if ((x and (_COUNT.match(b) or y)) or
        ((_NUMUNIT.match(a) or x or a in _TIME or _COUNT.match(a) or _DAY(a))
         and (y or _NUMUNIT.match(b) or b in _TIME or b == "반" or _DAY(b)))):
        if not a.endswith(("부터", "까지", "에는", "에서")):
            return None
    if a in _PRE or a in _NEXT or _DEPEND.match(b) or (_TITLE.match(b) and not _CASE(a)):
        return None
    if b in ("가", "를", "을", "에", "의", "은", "는", "만", "도", "와", "과", "에게", "에서", "로", "으로", "까지", "부터"):
        return None
    if a in ("수", "쑤", "줄", "쭐", "것", "껏", "좀", "꼭", "못", "안") or b.startswith(("이라고", "라고", "이라는", "이라며")):
        return None
    if a.endswith(("고", "지", "게", "해", "어", "아", "여", "줘", "봐", "려", "고자", "도록", "기로")) and _AUX.match(b):
        return None
    if a.endswith(("라고", "다고", "자고", "냐고", "하며", "라는", "다는")) and _REPORT.match(b):
        return None
    if b in _NEXT:
        return .98
    if a.endswith(("고","다")) and b.startswith(("나니","나니까","보니","나면","보면")):
        return None
    if b in ("오랜만에","문득","어느새","드디어","갑자기","아무래도","마침","그러고","거기서","이제야"):
        return .91
    if a in ("오랜만에","문득","어느새","드디어","갑자기","아무래도","마침","이제야"):
        return None
    if _CLAUSE(a):
        return .92
    if _modifier(a) or b.startswith(("위해", "위한", "관한", "대한", "관련", "대해", "관해", "통해", "따라", "같이", "함께")):
        return None
    if _LINK(a) and a not in ("광고", "사고", "화면", "라면"):
        return .79
    if _CASE(a):
        return .7
    if len(a) > 1 and a.endswith(("에", "로", "도", "서", "이", "가", "께", "씩", "쯤", "만", "경")):
        return .52
    if a.endswith(("을", "를", "과", "와", "랑")):
        return .39
    if (ord(a[-1])-0xac00) % 28 in (4, 8) or len(a) == 1:
        return .05
    return .18


def boundaries(c, d, speed=1.):
    """Return {zero-based word index: strength in (0,1]} without modifying c or d.

    Optional c['quote_spans'] gives half-open word spans before quotes were lost.
    The final word never appears. Input comma tokens (50) are mandatory anchors.
    """
    ws, ids = c["ws"], c["ids"]
    n = len(ws)
    if not (math.isfinite(speed) and speed > 0):
        raise ValueError("positive finite speed required")
    if len(ids) != len(d) or any(not math.isfinite(v) or v <= 0 for v in d):
        raise ValueError("one positive frame count per token required")
    end = [i for i, t in enumerate(ids) if i and (t <= 2 or t >= 49)]
    if len(end) != n:
        raise ValueError("word count does not match token boundaries")
    if n < 2:
        return {}
    # prefix[k] is elapsed time at the boundary after word k-1. Do not
    # multiply d by speed again. Exclude leading and terminal silence.
    prefix = [0.]
    start = 1
    for pos in end:
        prefix.append(prefix[-1] + sum(d[start:pos+1]) / 80.)
        start = pos+1
    prefix[-1] -= d[-1]/80.
    fixed = [i+1 for i in range(n-1) if ids[end[i]] == 50]
    fixed_set = set(fixed)
    chosen = {k-1: .58 if (k == 1 and len(ws[0]) <= 3) or k-1 in fixed_set else .83 for k in fixed}
    # Evaluate each gap once. Existing model pauses can anchor a breath.
    ranks = [None] + [_rank(a, b) for a, b in zip(ws, ws[1:])] + [None]
    for k in c.get("attached",()):
        ranks[k+1]=None
    for j, word in enumerate(ws):
        if _ORG.match(word):
            for k in range(j, max(0, j-3), -1):
                left = ws[k-1]
                if len(left)>4 or _CASE(left) or _LINK(left) or left.endswith(("을","를","에","로","구","까지","에서","과","와")):
                    break
                ranks[k] = None
    for a, b in c.get("quote_spans", ()):
        if not 0 <= a < b <= n:
            raise ValueError("invalid half-open quote span")
        if prefix[b] - prefix[a] <= 4.2:
            ranks[a+1:b] = [None] * (b-a-1)
        for k in (a, b):
            if ranks[k] is not None:
                ranks[k] = max(ranks[k], .75)
    for k in range(1, n):
        if ranks[k] is not None:
            pause = float(d[end[k-1]]) * speed
            ranks[k] = min(1., ranks[k] + .25 * min(1., max(0., (pause-3)/10)))
    target = 2.43 * min(1.15, max(.86, speed**-.3))
    # Shortest path over word boundaries. The convex duration term prevents
    # dividing a run greedily and leaving a very short trailing fragment.
    for lo, hi in zip([0]+fixed, fixed+[n]):
        if hi-lo < 4 or prefix[hi]-prefix[lo] < 1.38*target:
            continue
        best = {lo: (0., None)}
        for j in range(lo+2, hi+1):
            if j != hi and ranks[j] is None:
                continue
            options = []
            for i in reversed(best):
                length = (prefix[j] - prefix[i]) / target
                if j-i < 2 or length < .47:
                    continue
                if length > 2.4 and options:
                    break
                penalty = 0. if j == hi else 1.50 - 1.95*ranks[j]
                cost = best[i][0] + 4*(length-1)**2 + penalty
                options.append((cost, i))
            if options:
                best[j] = min(options)
        k = best[hi][1]
        while k != lo:
            chosen[k-1] = round(.24 + .57 * ranks[k], 3)
            k = best[k][1]
    return dict(sorted(chosen.items()))
