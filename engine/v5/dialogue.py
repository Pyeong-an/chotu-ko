"""Text-only discourse cues, contrastive focus and phrasing. No previous audio is used."""
import re
import numpy as np
import frontend
from v3 import phrasing
from v4.release import word_spans
from v5 import korean
from v5.intent import pick,signals
from v5.linguistic import words,kind,features,TIME,NUMBER,WH,NEG,DEGREE,LNK,CONTRAST

# The source corpus consists mainly of isolated read sentences. The cross-turn
# planner is rule-based. Learned phrase patterns come from the single-speaker recordings.
MODES={
 'comfort':r'괜찮|위로|애썼|애썻|수고|고생|지쳤|지쳐|피곤|아프|아파|힘들|속상|지치|울고|슬프|걱정|아쉽|미안|실망|안타깝|불안|긴장|떨려|잃어|넘어졌|무섭|안심|쉬어|외롭|지친|기운|실패|잘못|다쳤|다치|죄송|조심스럽|낙심|마음이 무거|힘이 없|못했|안 됐',
 'bright':r'축하|기뻐|기쁜|기쁘|기분이 좋|신나|신났|성공|합격|우승|해냈|드디어|좋은 소식|기다리던|반가|반갑|멋지|멋져|최고|대단|잘했|잘됐|기대|고마워|덕분|설레|환영|신기|즐겁|놀라|신난|행복|꿈이 이루|다행',
 'urgent':r'급해|급하|긴급|당장|서둘|빨리|늦겠|시간이 없|놓치|황급|급히|얼른|서두|곧 출발',
 'quiet':r'조용|잠들|자고 있|깰까|도서관|속삭|한밤|밤이 깊|아기|자는 중|조심히|편안|천천히|잠이|잘 자|잘자',
 'formal':r'안내|방송|보고서|공식|발표|고객|여러분|회의|공손|정중|공지|부탁드|드립니다|주십시오|하십시오|말씀드리',
 'doubt':r'정말이야|설마|믿기|믿을 수|맞아\?|진짜\?|확실|의심|말도 안|잘못 들|다시 한 번|진심|뜻밖|뜻 밖|믿어지',
}
RX={k:re.compile(v) for k,v in MODES.items()}
SUPPORT=re.compile(r'고단|피로|몸살|어지러|속이 안|불편|아프|결리|무거워|외로|지루|서운|실수|잊었|놓쳤|못하겠|곤란|고민|잃었|막막|걱정|무섭|무리|겁나|긴 하루|바빴|혼나|안 풀|잘 안|힘드|힘든|부담|떨리|울었|쓸쓸|헤어|아쉽|무겁|시들|가뭄|부족|불편|속이 상|어려워|걱정|복잡해|넘어져|불편|아직 멀')
ENJOY=re.compile(r'근사|예쁘|아름|맛있|환상|최고|놀랍|특별|멋있|으뜸|놀랐|즐거|보고 싶|기다렸|여행|소풍|반갑|행운|들떠|좋다|좋아요|좋네|좋겠다|좋은|좋아해|기대돼|다행|상 받|수상|장학금|당첨|우승|기념|생일|초대|입학|졸업|보너스|해결|선물|도착했|끝냈|완성')
def background(s):
    if not s:return 'neutral'
    r=mood(s)
    if r in ('quiet','urgent','comfort','doubt'):return r
    if re.search(r'촉박|빠듯|마감|지각|서두르|시급|코앞|급한|곧 떠|떠나기 직전|시간 없',s):return 'urgent'
    if SUPPORT.search(s):return 'comfort'
    if ENJOY.search(s):return 'bright'
    if re.search(r'못 믿|말이 돼|농담|설마|도저히|도대체|불가능|황당|어떻게 그|하나도 없|도 없이|가능할|가능해|가능하|일 리|하나만으로',s):return 'doubt'
    if re.search(r'차분|천천히|편하게|휴식|차근차근|서두르지|서두를 필요|누워|편안|쉬자|쉬고|방해|몰래|시끄러|방 안|깰까',s):return 'quiet'
    if re.search(r'알려 ?주세요|안내해|도와주|부탁|문의|연락 ?주|찾아뵙|주실래|보내 ?주',s):return 'formal'
    return r
def mood(s):
    for m in ('quiet','urgent','comfort','bright','doubt','formal'):
        if RX[m].search(s):return m
    return 'neutral'

def request(s):
    if re.search(r'몇 ?시|언제|며칠|몇 월|무슨 요일|어느 날|어느 때|몇 요일|무슨 날|몇 년|시각이|시간이 언제',s):return 'when'
    if re.search(r'누구|누가|누굴|어떤 분|어느 분|어떤 사람|어느 사람',s):return 'whom' if re.search(r'누구를|누굴|누구에게|누구랑|누구하고|누구한테',s) else 'who'
    if re.search(r'어디|어느 (?:곳|지역|동네|도시|쪽)|무슨 역|장소가|장소는',s):return 'where'
    if re.search(r'얼마|몇|수량|가격|개수|어느 정도|비용',s):return 'quantity'
    if re.search(r'왜|무슨 이유|무엇 때문|어째서',s):return 'why'
    if re.search(r'어떻게|뭘로|무엇으로|교통편|무슨 방법|어떤 방법',s):return 'how'
    if re.search(r'뭐|무슨|무엇|어떤|어느|뭘',s):return 'what'
    return 'yesno' if '?' in s else ''

def stem(s):
    return re.sub(r'(?<=[가-힣])(?:에게서|에서도|부터는|에서|에게|으로|한테|까지|께서|이랑|하고|에는|이나|는|은|만|도|이|가|을|를|로|랑|에|와|과)$','',s)

def locate(ws,previous,role):
    n=len(ws)
    focus=np.zeros(n,'f')
    prev={stem(t) for t in words(previous)}
    novel=np.array([0. if stem(t) in prev else 1. for t in ws])
    q=request(previous)
    if q and previous.endswith(('.', '!')) and not any(WH.match(w) for w in words(previous)):
        q=''
    selected=None
    if previous and q:
        score=[]
        for i,t in enumerate(ws):
            time=bool(TIME.search(t) or re.search(r'(아침|오늘|모레|전날|지금|다음주|월요일|저녁|[월화수목금토일]요일|정오|한낮|주말)',t))
            quantity=bool(NUMBER.match(t) or re.match(r'^(두|한|세|네|다섯|여섯|일곱|여덟|아홉|열)$',t))
            who=t.endswith(('이가','가','께서','이는','은','는','이','제가','내가','우리가','친구','님','씨'))
            where=t.endswith(('에서','으로','로','에','쪽','앞','역','집','옆','앞에서','옆에서','아래','근처','학교','공원','도서관','카페'))
            what=t.endswith(('을','를','걸','과','이랑'))
            s={'who':2.*who-1.*time-.8*where,'whom':2.*t.endswith(('한테','과','와','이랑','하고','랑','에게','를','을')),
               'when':2.6*time+.5*quantity,'where':2.*where-1.5*time,
               'what':1.9*what-.75*time-.55*where,'how':2.*t.endswith(('로','으로','서','타고','걸어','하게','히'))+.4*(i==n-1),
               'quantity':2.2*quantity,'why':2.*t.endswith(('서','니까','라','해서','때문에','거든요','느라','라고','어서')),
               'yesno':1.4*bool(NEG.match(t) or t in ('네','예','응','맞아','그래','맞아요'))}.get(q,0.)
            if q=='when' and '시' in t and ('몇' in previous or '시간' in previous):s+=.65
            if q=='who' and t.endswith(('가','께서')):s+=.6
            if q=='when' and signals(t)[4]:s+=1.8
            if q=='where' and time:s-=1.
            if q=='what' and t.endswith(('은','는','가','이')) and not time:s+=.85
            if q=='where' and '에서' in t:s+=.35
            if q=='what' and ('색' in previous and '색' in t):s+=2.
            if t in ('아','저기','어','응','네','아니','아니요','글쎄','음') and q!='yesno':s-=2.
            s+=novel[i]*.84-.13*i/max(1,n)-.35*(i==n-1 and n>1 and not time and not quantity)
            if q=='what' and t.endswith(('는','은','가','께서')):s-=.78
            score.append(s)
        selected=int(np.argmax(score))
        prediction=pick(ws,words(previous),q)
        if prediction:
            candidate,margin=prediction
            if candidate!=selected and margin>.16:
                value=score[candidate]+min(3.8,.6+.72*margin)
                if value>score[selected]:selected=candidate
        if max(score)>.25:
            focus[selected]=1.0 if q!='yesno' else .64
            if q in ('when','quantity') and selected and NUMBER.match(ws[selected]) and NUMBER.match(ws[selected-1]):
                focus[selected-1]=.45
            # Gently compress already-mentioned material after new information.
            focus[selected+1:]-=.29
            if selected:focus[:selected]-=.22
    elif previous and (novel==0).any() and novel.any():
        focus+=np.where(novel==0,-.23,.10).astype('f')
        if n>1:focus[int(np.argmax(novel))]+=.3
    for i,t in enumerate(ws):
        if role=='open' and WH.match(t):focus[i]=max(.62,focus[i])
        if t.endswith(('아니라','아니고','말고','보다는','아니라서','대신')) and i<n-1:focus[i+1]=1.05
        if t.endswith(('만','조차','까지도','밖에')) and len(t)>1:focus[i]=max(.38,focus[i])
        if DEGREE.match(t):focus[i]=max(.42,focus[i])
        if NEG.match(t):focus[i]=max(.32,focus[i])
        if i>0 and ws[i-1] in ('아니','아뇨','아니요','대신','하지만','그런데'):focus[i]=max(.57,focus[i])
    return focus

def plan(text,context=''):
    # Keep punctuation strength before the phonetic layer folds "..." to a stop.
    norm=frontend.normalize(korean.spoken(text))
    clauses=list(re.finditer(r'([가-힣][가-힣 ,:;]*)([.!?… ]*|$)',norm))
    prev=frontend.normalize(context)[-200:]
    results=[]
    for ix,m in enumerate(clauses):
        unit=m[1].strip()
        punct=m[2].strip()
        ids=phrasing.encode(unit+punct)
        spans=word_spans(ids)
        marks=[ids[b-1] for _,b in spans]
        ws=words(unit)
        if not ws:continue
        if len(ws)!=len(spans):raise ValueError('word segmentation')
        tail=('…' in punct or '...' in punct) and '?' not in punct
        role=kind(ws,52 if tail else marks[-1])
        if not punct and (WH.match(ws[0]) or any(WH.match(w) for w in ws)) and re.search(r'(니|까요|야|인가요|어떻게|어디|언제|나요|는지요|하죠|가요|죠)$',ws[-1]):
            role='open'
        if role in ('open','offer','confirm','check','choice') and ids[-1]==1:
            ids[-1]=marks[-1]=49
        style=mood(unit)
        prior=background(prev)
        if style=='neutral' and role=='exclaim':style='bright'
        if style=='neutral' and re.match(r'^(와|우와|야호|어머|세상에)(?: |,|$)',unit):style='bright'
        if prev and request(prev)=='yesno' and style==prior=='neutral':prior='answer'
        results.append(dict(ids=ids,ws=ws,marks=marks,cues=features(ws,marks),kind=role,
                            style=style,background=prior,focus=locate(ws,prev,role),
                            request=request(prev),tail=tail,index=ix,more=ix+1<len(clauses)))
        prev=unit+punct
    if not results:raise ValueError('no Korean speech')
    return results
