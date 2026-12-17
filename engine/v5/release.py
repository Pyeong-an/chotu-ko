"""v5. Plan one utterance at a time, then emit the waveform in bounded blocks."""
import numpy as np
import portable as p
from v3 import phrasing
from v3.release import load_weights as read_weights,improve
from v3.vocal_np import Generator
from v4.release import encode,word_spans,Brightness,linked
from v5.dialogue import plan,NUMBER,LNK,CONTRAST


# Semitones. Estimated from train-only recording targets and development synthesis.
from voice_assets import table
CALIBRATION=table('endings.json')
ST=12/np.log(2)*.24702926
# Baseline, pitch span factor, duration factor, pause, level, voicing offset.
MOOD={
 'neutral':(0,1,1,0,0,0),
 'comfort':(-.90,.87,1.075,.047,-.06,.052),
 'quiet':(-1.18,.84,1.085,.05,-.115,.065),
 'bright':(1.18,1.10,.965,-.015,.045,-.012),
 'formal':(-.27,.94,1.015,.013,.01,0),
 'urgent':(.64,1.07,.91,-.04,.055,-.018),
 'answer':(-.22,.96,1.01,.01,0,0),
 'doubt':(.80,1.085,1.04,.03,-.012,.018)
}

def settings(c):
    v=np.array(MOOD[c['style']],dtype=float)
    if c['background']!='neutral':
        bg=np.array(MOOD[c['background']])-np.array(MOOD['neutral'])
        v+=bg*(.9 if c['style']=='neutral' else .21 if c['style']==c['background'] else .69)
        if c['style']=='bright' and c['background'] in ('comfort','quiet'):
            v-=.57*(np.array(MOOD['bright'])-np.array(MOOD['neutral']))
    bias,span,rate,space,gain,air=v
    role=c['kind']
    if role=='exclaim':bias+=.36;span*=1.05
    if role=='trailing':rate*=1.08;gain-=.05;space+=.135
    if role=='report':bias-=.15
    if role=='open':span*=.96
    if role in ('soft','realize','promise'):rate*=1.025
    if role in ('offer','suggest'):bias+=.22
    return dict(pitch=.974*2**(bias/12),level=1.025,contrast=1.055,top=1.43,spread=1.01*span,
                mix=.81,noise=.83,smooth=.36,pace=1.078*rate,jitter=.0085,temp=.69,
                emphasis=1.04,rate=.11,sample=.13,gap=.093+space,onset=1.075,
                pause=1.15,air=.08+air,shelf=.30,gain=gain,focus_scale=1.2 if c['request'] else 1.,calibrate=True)

def style(w,x,c,seed,o):
    spans=word_spans(c['ids'])
    pool=np.stack([x[a:b].mean(0) for a,b in spans])
    h=p._silu(pool@w['pred.context.weight'].T)
    z=np.pad(h,((1,1),(0,0)))
    nearby=np.concatenate((z[:-2],z[2:],np.broadcast_to(h.mean(0),h.shape)),axis=1)
    info=nearby@w['pred.merge.weight'].T+c['cues']@w['pred.text.weight'].T
    score=p._linear(w,'pred.style.2',p._silu(p._linear(w,'pred.style.0',pool+info)))
    logits=(score-score.max(1,keepdims=True))/o['temp']
    prob=np.exp(logits)
    prob/=prob.sum(1,keepdims=True)
    centers=w['pred.centers']
    codes=prob@centers
    if o['sample']:
        rng=np.random.default_rng(seed+219)
        chosen=[rng.choice(len(row),p=row) for row in prob]
        codes+=(centers[chosen]-codes)*o['sample']
    codes[:,:5]*=o['emphasis']
    codes[:,6]+=o['rate']
    focus=c['focus']*o['focus_scale']
    codes[:,:5]+=focus[:,None]*np.array([.14,.27,.26,.12,.025])
    codes[:,5]+=.24*focus
    codes[:,6]+=.18*focus
    if c['kind']=='trailing':codes[-1,6]+=.53
    addition=np.zeros((len(x),12),'f')
    x=x.copy()
    for j,(a,b) in enumerate(spans):
        l=max(a,1)
        n=b-1-l
        addition[a:b,:8]=codes[j]
        if n>0:
            r=np.linspace(-1,1,n)
            addition[l:b-1,8]=r
            addition[l:b-1,9]=r*r-.5
        addition[a:b,10]=np.clip((n-6)/5,-1,2)
        addition[a:b,11]=np.clip((len(spans)-1-j)/3,0,1)
        x[a:b]+=.18*info[j]
    return x+addition@w['pred.cond.weight'].T

def durations(w,x,c,speed,o):
    ids=c['ids']
    logd=p._linear(w,'pred.duration.2',p._silu(p._linear(w,'pred.duration.0',x))).ravel()+1.5
    initial=np.exp(logd.clip(0,4.3))*o['pace']/speed
    spans=word_spans(ids)
    ws=c['ws']
    focus=c['focus']*o['focus_scale']
    for j,(a,b) in enumerate(spans):
        l=max(1,a)
        initial[l:b-1]*=1+.105*focus[j]
        if j==len(ws)-1:
            if c['kind'] in ('check','request','realize','soft','promise','offer'):initial[max(l,b-4):b-1]*=1.045
            if c['kind']=='trailing':initial[max(l,b-4):b-1]*=1.25
        if j and focus[j]>.7 and ids[a-1]==2:initial[a-1]=max(initial[a-1],2.4/speed)
    for i,t in enumerate(ids):
        if 2<t<49 and phrasing.VOCAB[t][0]=='L':initial[i]*=o['onset']
        if t==2:initial[i]*=o['pause']
    d=np.rint(initial).clip(1,50).astype(int)
    for j,(a,b) in enumerate(spans):
        i=b-1
        if ids[i]==50:
            short=(j==0 and len(ws[0])<=3) or (j and c['marks'][j-1]==50)
            d[i]=int(np.clip(d[i],round((7 if short else 10)/speed),round((12 if short else 19)/speed)))
        if ids[i]==2:
            bind=linked(ids,i) or NUMBER.search(ws[j]) and j+1<len(ws) and NUMBER.search(ws[j+1])
            d[i]=min(d[i],round((3 if bind else 16)/speed))
            if not bind and j+1<len(ws) and CONTRAST.match(ws[j+1]) and len(ws)>5:d[i]=max(d[i],round(5/speed))
    d[0]=int(np.clip(d[0],4,10))
    d[-1]=int(np.clip(d[-1],5,10))
    return d

def contour(c,d,speed,o):
    # Text-conditioned relative prominence. It is reproducible across reruns.
    n=int(d.sum())
    pitch=np.zeros(n,'f')
    level=np.full(n,o['gain'],'f')
    ends=np.r_[0,d.cumsum()]
    focus=c['focus']*o['focus_scale']
    for j,(a,b) in enumerate(word_spans(c['ids'])):
        start=int(ends[max(a,1)])
        end=int(ends[b-1])
        if end<=start:continue
        u=np.arange(end-start,dtype='f')/(end-start)
        bell=np.sin(np.pi*(u**.79))**2
        pitch[start:end]+=focus[j]*(1.48*bell+.26)
        level[start:end]+=focus[j]*(.102*bell+.033)
        if j<len(focus)-1 and c['marks'][j]==50:
            pitch[start:end]+=.5*u*u
        if j and focus[j-1]>.72:pitch[start:end]-=.32*(1-u)
    kind=c['kind']
    remain=(n-d[-1]-np.arange(n))*speed
    near=np.clip(1-remain/22,0,1)
    near=near*near*(3-2*near)
    if kind=='trailing':
        pitch+=near*1.4
        level-=near*.19
    if kind=='open':pitch-=near*1.25
    if kind=='choice':pitch-=near*1.7
    if kind=='exclaim':pitch+=1.12*np.exp(-((remain-15)/8)**2)-.42*near
    if kind in ('soft','realize','promise'):pitch+=.55*near
    if kind=='report':pitch-=.35*near
    if o['calibrate']:
        delta=CALIBRATION.get(kind,0.)
        pitch+=near*delta
    if c['more'] and kind in ('neutral','report','polite','familiar'):pitch+=near*.42
    return pitch/ST,level



