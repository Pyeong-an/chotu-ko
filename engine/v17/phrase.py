from voice_assets import asset
import numpy as np

def load():
    blob=asset('phrase.bin')
    params=[]
    k=0
    for shape in [(20,103),(20,),(16,20),(16,),(8,16),(8,)]:
        n=int(np.prod(shape))
        gain=np.frombuffer(blob,'<f4',1,k)
        params.append(np.frombuffer(blob,'i1',n,k+4).reshape(shape).T*gain)
        k+=4+n
    assert k==len(blob)
    return params
PARAM=load()

def tempo(c,spans,d,cuts,speed,o):
    ids=c['ids']
    if len(spans)<2 or len(spans)!=len(c['cues']):return
    strong=[ids[max(1,a)] in (4,7,11,12,13,15,16,17,18,19,20) for a,b in spans]
    x=np.column_stack((c['cues'],strong)).astype('f')
    adj=np.pad(x[:,22:],((1,1),(0,0)))
    x=np.column_stack((x,adj[:-2],adj[2:]))
    for i in (0,2,4):
        x=x@PARAM[i]+PARAM[i+1]
        if i<4:x=x/(1+np.exp(-x))
    o['intonation']=x
    n=len(x)
    heft=o.get('timing',1.)
    last=0
    for j,(a,b) in enumerate(spans):
        a=max(1,a)
        if b-a<2:continue
        link=c['cues'][j,31] or c['ws'][j].endswith(('니까','지만','다가','더니','고서','보니'))
        end=b-1
        if j<n-2 and j-last>=1 and j not in cuts and j-1 not in cuts and j+1 not in cuts and j not in c.get('attached',()):
            intro=(j==1 and n>=6 and c['cues'][j,40] and c['cues'][j-1,40] and len(c['ws'][j])>=3)
            if intro or link or x[j,7]>1.48 or (n>=5 and c['cues'][j,40] and x[j,7]>.38 and j-last>=2):
                cuts[j]=.62 if link or intro else .45
                d[end]=max(d[end],round((10 if link or intro else 7)*heft/speed))
        if j in cuts:last=j+1
        # Vowel length follows local tempo. Avoid moving word boundaries inside a liaison.
        delta=np.clip((x[j,6]-.32)*.17,-.14,.16)
        ii=[k for k in range(a,end) if 21<=ids[k]<=41]
        if ii:
            for k in ii:
                if d[k]*speed<4:continue
                adjust=delta + (.095 if k==ii[-1] and j in cuts else 0)
                if k!=ii[-1] and len(ii)>2 and j not in cuts:adjust-=.03
                d[k]=max(2,round(d[k]*(1+heft*adjust)))
    for j in cuts:
        end=spans[j][1]-1
        if d[end]*speed>14:d[end]=max(2,round(d[end]*.89))
    # Avoid a long run through a connective when the parser finds no comma.
    if n>=7:
        for j in range(2,n-2):
            if any(abs(j-i)<=1 for i in cuts) or j in c.get('attached',()):continue
            if c['ws'][j].endswith(('고','보니','더니','나니','다가','길래','는데','니까','면서','지만','으며')) and len(c['ws'][j])>=2:
                if c['ws'][j+1].startswith(('있','싶','계','나니','나서','싶어','보니','말았')):continue
                end=spans[j][1]-1
                d[end]=max(d[end],round(9/speed))
                cuts[j]=.55
    order=sorted(cuts.items())
    cuts.clear();cuts.update(order)

def melody(c,spans,d,cuts,speed,o,dp,dv):
    if 'intonation' not in o:return
    x=o['intonation']
    loc=np.r_[0,d.cumsum()]
    pitch=np.clip(x[:,:5],-1.65,1.55).astype(float)
    amp=o.get('melody',1.)
    center=pitch.mean(1,keepdims=True)
    mov=pitch-center
    lines=mov*1.08+.43*(center-center.mean())
    pos=[];f0=[];volume=[]
    for j,(a,b) in enumerate(spans):
        left=loc[max(a,1)];right=loc[b-1]
        if right<=left:continue
        l=lines[j]
        weight=.5 if len(x)<4 else 1.
        if j==len(x)-1:
            l=l*np.array([.86,.82,.54,.38,.23])
        else:
            if j in cuts:
                l=l+np.array([0,0,-.04,.08,.21])*cuts[j]
            if j-1 in cuts:l=l+np.array([.14,.25,.12,0,0])*cuts[j-1]
        beat=.55+.45*min(1,(right-left)*speed/23)
        pos.extend(left+(right-left)*np.arange(.1,1,.2))
        f0.extend(l*weight*beat)
        volume.extend((.17*(x[j,5]-.53)+.10*mov[j])*weight)
    if len(pos)<2:return
    t=np.arange(len(dp))+.5
    win=np.hanning(11);win/=win.sum()
    def curve(y):
        a=np.interp(t,pos,y)
        return np.convolve(np.pad(a,5,mode='edge'),win,'valid')
    dp+=amp*curve(f0).clip(-.60,.58)
    dv+=amp*curve(volume).clip(-.16,.14)
    # Connective boundaries shape a breath group, not a separate reset per word.
    start=loc[1]
    for j in [*cuts,len(spans)-1]:
        end=loc[spans[j][1]-1]
        if (end-start)*speed>48:
            u=(np.arange(end-start)+.5)/(end-start)
            arch=np.exp(-((u-.23)/.24)**2)
            fall=u*u
            depth=min(1.,(end-start)*speed/115)
            move=(.15*arch-.095*fall)*depth
            if j==len(spans)-1 and c['kind'] in ('open','check','offer','confirm'):move*=1-u
            dp[start:end]+=move
            dv[start:end]+=.07*(arch-fall)*depth
        start=loc[spans[j][1]]

def steady(source,o):
    # Two-frame lookahead, with voiced and formant-change protection.
    buf=None
    for f,final in source:
        if not len(f) and buf is None:
            yield f,final
            continue
        buf=np.concatenate((np.repeat(f[:1],2,0) if buf is None else buf,f))
        if final:buf=np.pad(buf,((0,2),(0,0)),mode='edge')
        n=len(buf)-4
        if n<1:continue
        w=np.lib.stride_tricks.sliding_window_view(buf,5,axis=0)
        x=buf[2:n+2].copy()
        v=((w[:,1,:]*.465+.684-.36)*2).clip(0,1)
        dist=np.mean((w[:,3:17]-x[:,3:17,None])**2,axis=1)
        weights=(v+.02)*np.exp(-dist*.83)*np.array([.09,.23,.36,.23,.09])
        weights/=weights.sum(1,keepdims=True)
        smooth=np.einsum('ncf,nf->nc',w,weights)
        gate=o.get('steady',.6)*v[:,2:3]**2
        x[:,3:55]+=gate*(smooth[:,3:55]-x[:,3:55])
        x[:,87]+=.68*gate[:,0]*(smooth[:,87]-x[:,87])
        x[:,0]+=.48*gate[:,0]*(smooth[:,0]-x[:,0])
        buf=buf[n:].copy()
        yield x,final
