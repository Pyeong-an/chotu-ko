"""Surface Korean features shared by the acoustic trainer and the local renderer."""
import re
import numpy as np
import frontend

def words(text):
    return re.findall(r'[가-힣]+',text)

WH=re.compile(r'^(누가|누구|누굴|누군|누게|어느|어디|언제|뭐|무엇|무슨|몇|왜|어떻|어떡|어떤|어때|얼마|얼마나|웬|어찌)')
LNK=re.compile(r'(지만|으나|는데|은데|한데|어서|아서|해서|하니|길래|다가|으며|면|면서|니까|더니|도록|는데도|느라|자마자|으므로|으니|든지|거나|려고|었고|하고|는데요|텐데)$')
CONTRAST=re.compile(r'^(하지만|그래도|반면|그런데|아니|대신|다만|오히려|그렇지만|말고|보다는|그치만|근데)')
NEG=re.compile(r'^(안$|못$|아니|않|없|말고|말아|절대|싫|금지|아뇨|불가능)')
DEGREE=re.compile(r'^(정말|참$|아주|너무|진짜|가장|특히|꼭$|제발|딱$|훨씬|무척|바로|분명|무려|엄청|완전|절대)')
TIME=re.compile(r'^(지금|오늘|이번|지난|다음|아까|내일|어제|모레|매일|오전|오후|아침|점심|저녁|밤에|새벽|방금|조금|이따|일찍|늦게|곧$|작년|올해|내년|주말|평일|[월화수목금토일]요일)|(?:분|년|개월|주일|시간|시|요일|시쯤|시경)(?:부터|에|까지|쯤|는|야|예요)?$')
NUMBER=re.compile(r'^(?:영|일|이|삼|사|오|육|칠|팔|구|십|백|천|만|억|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무|서른|마흔|쉰)+(?:시|초|명|개|분|살|번|원|층|장|권|대|배|잔|마리|가지|컵|달|병|킬로|퍼센트|미터|대|일|월|년|시간|킬로그램|그램|도)')
ROLE_NAMES=('neutral','report','polite','familiar','request','command','suggest','promise',
            'confirm','open','choice','check','offer','delight','realize','soft','trailing','exclaim')
def kind(ws,mark):
    if not ws:return 'neutral'
    end=ws[-1]
    ask=mark==49
    if mark==1:
        # Avoid interpreting ambiguous -나요 words like 만나요 as questions.
        ask=bool(re.search(r'(습니까|입니까|인가요|는가요|할까요|을까요|줄까요|할래요|줄래요)$',end))
    if ask:
        if any(x in ('아니면','혹은','또는') or x.endswith(('인가','을까','을래','할래')) for x in ws[:-1]):return 'choice'
        if any(WH.match(w) for w in ws):return 'open'
        if re.search(r'(맞죠|맞지|지요|죠|잖아|그치|그렇지|지|지요|맞나요)$',end):return 'check'
        if re.search(r'(줄래요?|실래요|을래요?|할래요?|을까요|할까요|볼까요|까요|줄까|할까|드릴까|겠니|줄래|주시겠어요)$',end):return 'offer'
        return 'confirm'
    if mark==51:return 'exclaim'
    if mark==52:return 'trailing'
    if re.search(r'(주세요|주십시오|세요|십시오|주실래요|줘요?|주시기|바랍니다|부탁드립니다|주렴)$',end):return 'request'
    if re.search(r'(읍시다|봅시다|합시다|갑시다|자꾸나|하자|가자|먹자|보자|놀자|자요)$',end):return 'suggest'
    if re.search(r'(마라|지마|해라|거라|아라|어라|하시오|시오|세요|해봐|봐라)$',end) or end in ('마','줘','해봐','봐'):return 'command'
    if re.search(r'(게요|께요|겠습니다|줄게|갈게|할게|올게|할께|올께|갈께|줄께)$',end):return 'promise'
    if re.search(r'(군요|구나|구먼|네요|는데요|네|잖아요|잖아|더라|군|구먼요)$',end):return 'realize'
    if re.search(r'(거든요?|는데|은데|같아서|라서|해서|지만|니까|면서|더라고요|다고요|텐데|죠|지요|지)$',end):return 'soft'
    if re.search(r'(니다|노라|다고|된다|한다|있다|했다|없다|였다|이다|았다|었다|운다|다)$',end):return 'report'
    if end.endswith('요'):return 'polite'
    if end.endswith(('어','야','아','해','래','봐','자','거든','냐','니','돼','걸','거야','해봐','걸요')):return 'familiar'
    return 'neutral'

def features(ws,marks):
    n=len(ws)
    v=np.zeros((n,48),dtype='f')
    start=0
    for j,t in enumerate(marks):
        if j+1<n and t in (2,50):continue
        seg=ws[start:j+1]
        typ=kind(seg,t)
        role=ROLE_NAMES.index(typ)
        v[start:j+1,role]=.75
        v[j,role]=1.35
        v[start:j+1,18]=float(t==49)
        v[start:j+1,19]=float(seg[-1].endswith(('요','니다','시오','니까')))
        v[start:j+1,20]=float(any(WH.match(w) for w in seg))
        v[start:j+1,21]=np.clip((sum(map(len,seg))-12)/12,-1,1.5)
        for i in range(start,j+1):
            x=ws[i]
            prev=ws[i-1] if i>start else ''
            after=ws[i+1] if i<j else ''
            v[i,22:]=[
                i==start,i==j,marks[i]==50,i>start and marks[i-1]==50,
                (i-start)/max(j-start,1),min(1.,(j-i)/3),.5**(j-i),
                (min(len(x),7)-3)*.33,
                bool(WH.match(x)),bool(LNK.search(x)),bool(CONTRAST.match(x)),bool(NEG.match(x)),
                bool(DEGREE.match(x)),bool(TIME.search(x)),bool(NUMBER.match(x)),
                x.endswith(('은','는','만','도','라도')), x.endswith(('이','가','께서')),
                x.endswith(('을','를')),x.endswith(('에','에서','까지','부터','한테','에게','로')),
                x.endswith(('과','와','랑','하고','이나','거나','며','고')),
                bool(after and frontend._split(x[-1])[2] in ('ㄴ','ㄹ') and after.startswith(('것','거','수','때','줄','께','꺼'))),
                bool(prev and CONTRAST.match(prev)),bool(prev and DEGREE.match(prev)),
                i==j-1, i>start and prev.endswith(('은','는','를','을')),i==start and x in ('네','응','예','어','오','아','아니','자','와','앗','음','글쎄','아니요')]
        start=j+1
    return v
