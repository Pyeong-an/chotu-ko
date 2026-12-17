"""Small word ranking model, trained by masking speech-corpus constituents."""
import re
import numpy as np
from v5.linguistic import NUMBER,TIME,WH

KEYS=('who','whom','what','when','where','how','quantity','why')
# Learned from the KSS training split by train_focus.py
from voice_assets import table
WEIGHTS=table('focus.json')

def lemma(s):
    return re.sub(r'(?<=[가-힣])(?:에게서|에서는|이라고|까지는|한테서|하고는|에도|에는|에서|에게|으로|한테|까지|쯤에|부터|이나|께서|이랑|하고|예요|이야|였어요|이나|이라도|은|는|가|이|을|를|와|과|로|도|에|엔|만|야)$','',s)

def signals(t):
    when=bool(TIME.search(t) or re.search(r'^[월화수목금토일]요일|(?:시|분|주|시간|년|요일|날|아침|낮|점심|저녁|밤|주말|새벽|내일|퇴근|출근|오전|오후|동안|방학|처음|마지막|먼저|차례|다음|직전|나중|그때|오랫동안|지난달|평일|이후|이전|주일|전날|무렵)(?:쯤|까지|에|엔|부터|이었어요|이에요|야|이야|입니다|에는|요|은|도|이|이라서)?$',t))
    number=bool(NUMBER.match(t) or re.match(r'^(하나|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무|스물|서른|마흔|오십|일곱|백|천|만|둘|셋|반|삼|십)$',t))
    place=bool(re.search(r'(에서|에서는|에|에는|에도|에게|까지|로|쪽|앞|안|옆|밖|뒤|역|교실|장|마을|동네|원|공항|집|학교|관|실|점|시장|길|식당|가게|은행|공간|공원|산|카페|정류장|문|층|근처|사이|근방|건물)(?:야|이에요|입니다|예요)?$',t)) and not when
    person=bool(re.search(r'^(제|내|네|너|그|나|저|우리|저희|그녀|걔|친구|엄마|아빠|언니|누나|할머니|할아버지|아버지|어머니|동생|오빠|형|부모님|아이|이모|삼촌)(?:가|이|는|은|야|예요|께서|랑|하고|요)?$|(?:님|씨|친구|선생|사람|학생|선수|가족|직원|사장|기사|작가|언니|이모|동생|엄마|아빠)(?:이|가|는|은|랑|하고|와|과|께서|예요|이에요|야|입니다)?$',t))
    return [t.endswith(('이','가','께서')),t.endswith(('는','은','만','도')),t.endswith(('을','를')),
            t.endswith(('와','과','랑','하고','한테','에게','에게서')),when,number,place,person,
            t.endswith(('에','에서','에는','까지')),t.endswith(('로','타고','히','게','아서','어서','처럼','씩')),
            t.endswith(('니까','어서','아서','라서','거든요','느라','때문에','해서','탓에')),
            t.endswith(('입니다','다','겠어요','할게','아요','어요','했어','었어','아요','했어요','지','해서','거예요')),
            t.endswith(('예요','이에요','거야','이야','야','입니다','인걸')),len(t)==1,
            t in ('어','아','어머','글쎄','그래','음','자','그럼','아니요','응','네','저기','근데','아니')]

def design(ws,prev):
    known={lemma(t) for t in prev if not WH.match(t)}
    qpos=next((i for i,t in enumerate(prev) if WH.match(t)),None)
    n=len(ws)
    out=[]
    for i,t in enumerate(ws):
        root=lemma(t)
        sim=any((x.startswith(root) or root.startswith(x)) and min(len(x),len(root))>=2 for x in known)
        idn=t in prev
        after=ws[i+1] if i+1<n else ''
        out.append(signals(t)+[i==0,i==n-1,i==n-2,i/max(1,n-1),min(5,len(t))*.2,
                idn,root in known,sim,abs((qpos or 0)/max(1,len(prev)-1)-i/max(1,n-1)) if qpos is not None else .5,
                bool(after and after.startswith(('개','분','장','살','권','시','잔','명','컵','번','마리','가지','시간','차례','대'))),
                bool(after and after.startswith(('때문','탓','덕분'))),bool(after and after.startswith(('타고','이용','걸어','통해')))])
    return np.array(out,dtype='f')

def pick(ws,prev,q):
    if len(ws)<2 or q not in KEYS or not WEIGHTS:return None
    X=design(ws,prev)
    val=X@np.array(WEIGHTS[KEYS.index(q)],'f')
    # Suppress a question's verb repeated with a different speech level.
    if len(ws)>1 and X[-1,11] and q not in ('how','why'):val[-1]-=1.35
    return int(val.argmax()),float(np.max(val)-np.partition(val,-2)[-2])
