"""Adult V17. Condition rounded vowel motion, glides and /h/ on local phones."""
from voice_assets import asset
import re
import numpy as np
import portable as p
from v8.release import prev,settings,connect,enumeration
from v6.release import shape,modify,formants,acoustic as original,GRID

_data=asset('motion.bin')
_raw=np.frombuffer(_data[:-336],dtype='i1').astype('f')/40
GATES=np.frombuffer(_data[-336:],dtype='<f2').astype('f').reshape(6,28)
M=_raw[:-112].reshape(40,7,27)
H=_raw[-112:].reshape(2,7,8)
PAIRS={(34,38):21,(29,41):23,(21,41):25}
GLIDE={23:21,27:25,33:29,38:34}
# Normalized cepstral response for a 522 Hz bell, with a smaller cut at 218 Hz.
BELL=np.array([5,3,-5,-17,-21,-23,-19,-7,8,19,27,29,20,13,2,-3,-5,-4,-2,1,2,2,1,0,-1,-2,-2],'f')*.01
def load_weights(path=None):
    from voice_assets import ARCHIVE
    return prev.read_weights(path or ARCHIVE)

def period(v):
    return next((n for n in range(1,len(v)//2+1) if len(v)%n==0 and v[:n]*(len(v)//n)==v),0)

def articulate(c,mark):
    # A run has no explicit word onsets. Recover the repeated motif and
    # condition the decoder on short boundaries without changing its phones.
    if c['tail'] or not mark or len(c['ws'])!=1:return c
    ids=c['ids'][1:-1]
    if len(ids)<3 or not all(21<=q<=41 for q in ids):return c
    unit=period(ids)
    if unit==1 and c['kind']=='exclaim':return c
    if not unit and len(ids)<4:return c
    unit=unit or 1
    text=c['ws'][0]
    if len(ids)!=len(text):return c
    groups=[text[i:i+unit] for i in range(0,len(text),unit)]
    cue=prev.plan(mark.join(groups))[0]
    if [q for q in cue['ids'] if 21<=q<=41]!=ids:return c
    cue['ids'][-1]=cue['marks'][-1]=c['ids'][-1]
    return dict(c,**{k:cue[k] for k in ('ids','ws','marks','cues','focus')},regroup=unit)

def patterns(c):
    ids=c['ids']
    result=[]
    if c['tail']:return result
    words=c['ws']
    spans=prev.word_spans(ids)
    spelling=len(words)>1 and all(len(w)==1 for w in words) and all(q<=2 or 21<=q<=41 or q>=49 for q in ids)
    for ix,(a,b) in enumerate(spans):
        i=max(a,1)
        while i<b-1:
            if not 21<=ids[i]<=41:i+=1;continue
            j=i+1
            while j<b-1 and 21<=ids[j]<=41:j+=1
            seq=ids[i:j]
            n=j-i
            unit=period(seq)
            alone=i==max(1,a) and j==b-1
            duplicate=alone and ((ix and words[ix-1]==words[ix]) or (ix+1<len(words) and words[ix+1]==words[ix]))
            # Distinguish deliberate iteration from a trailing exclamation or a sigh.
            if unit==1 and (n<3 or c['kind']=='exclaim' or (n==3 and len(words)>1 and ids[b-1]==50)):
                i=j;continue
            if c.get('regroup') or (spelling and n==1 and alone):
                result.append((i,j,n,'split' if c.get('regroup') else 'spaced'))
            elif unit or (n>=4 and alone):
                result.append((i,j,unit or 1,'run'))
            elif duplicate and n<=3:
                result.append((i,j,n,'spaced'))
            elif n>=2 and i==max(1,a) and (tuple(seq[:2]) in ((34,38),(29,41)) or (n>=3 and 38 in seq)):
                result.append((i,j,n,'single' if alone and len(words)==1 else 'word'))
            i=j
    return result

def cadence(c,runs):
    # Repeated units can be within a word, resegmented, or separated by spaces.
    ids=c['ids']
    phrases=[]
    for a,b,unit,mode in runs:
        if mode not in ('split','spaced','run'):continue
        for i in range(a,b,unit):
            if phrases:
                j,k=phrases[-1][-1]
                if ids[j:k]==ids[i:i+unit] and ids[k:i] in ([],[2],[50]):
                    phrases[-1].append((i,i+unit))
                    continue
            phrases.append([(i,i+unit)])
    beats={}
    for phrase in phrases:
        n=len(phrase)
        if n<2:continue
        for k,(i,j) in enumerate(phrase):
            # Shorten the middle of a group and recover length before the end.
            # Divide longer repetitions into phrases, avoiding singletons.
            pos=k/(n-1)
            block=3 if n%3==0 else 4
            reset=n>4 and k and k%block==0 and k+1<n
            end=n>4 and (k+1)%block==0 and k+2<n
            for h in range(i,j):
                beats[h]=(pos,k==0,k==n-1,bool(reset),end)
    return beats

def prepare(c,d,runs,speed,o):
    ids=c['ids']
    changed={}
    cuts=[]
    beats=cadence(c,runs)
    for a,b,unit,mode in runs:
        for i in range(a,b):
            k=i-a
            u=k%unit
            tag=PAIRS.get(tuple(ids[i:i+2])) if u+1<unit else None
            second=tag is None and u and tuple(ids[i-1:i+1]) in PAIRS
            if second:tag=PAIRS[tuple(ids[i-1:i+1])]
            beat=beats.get(i)
            changed[i]=(a,b,unit,u,mode,tag,beat)
            if mode=='word':
                if tag==23 and not second:
                    after=i>2 and ids[i-1]==2 and 21<=ids[i-2]<=41
                    d[i]=max(d[i],round((o.get('after',12) if after else 10.6)/speed))
                    if after:d[i-1]=max(d[i-1],round(o.get('before',2)/speed))
                continue
            if unit==1:
                n=14.6+int(ids[i] in GLIDE)*2+1.1*np.cos(i*1.51)
                n+=4.0*(i==b-1)
            else:
                n=(12.3 if u==0 else 12.9)+int(ids[i] in GLIDE)*1.8
                n+=.95*np.cos((i-u)*1.95)+3.5*(i==b-1)+1.0*(mode=='spaced')
            if mode=='single':n+=.8
            if mode in ('split','spaced'):
                n+=.65*np.sin(a*2.43)+1.1*(b==len(ids)-1)-.55
            if beat:
                pos,first,last,reset,end=beat
                arch=np.sin(np.pi*pos)
                lead=first or reset
                n=(14.5 if unit==1 else 12 if u==0 else 12.6)+1.85*(ids[i] in GLIDE)
                n+=1.3*(mode=='spaced')+1.25*(tag==23 and not second)
                n+=o.get('swing',1.11)*(1.5*lead-2.05*arch+1.3*end+last*(1+3.4*(u==unit-1)))
                n+=1.6*np.sin(2*np.pi*pos)*arch
                n+=.25*np.clip(d[i]*speed-n,-5,5)
                n*=np.clip(o['pace']/1.078,.91,1.1)
                n=max(n,10.25+1.3*(ids[i] in GLIDE))
            elif tag==23 and not second:n+=1.5
            d[i]=max(4,round(n*o.get('length',.98)/speed))
            if i>a:
                if u==0:cuts.append((i,1.))
                elif ids[i]!=ids[i-1]:cuts.append((i,o.get('inside',(.41 if beat and beat[2] else .32) if mode!='single' else .12)))
        if mode=='spaced' and ids[b]==2:
            d[b]=max(d[b],round(4/speed))
        if mode=='split' and b<len(ids)-1:
            d[b]=max(1,round(o.get('sep',2.45)/speed))
        if b-1 in beats and ids[b]==2 and not beats[b-1][2]:
            pos,first,last,reset,end=beats[b-1]
            n=(3.5 if mode=='spaced' else 1.9)+.49*first+.75*end-.6*np.sin(np.pi*pos)
            d[b]=max(1,round(n/speed))
    return changed,cuts

def places(c):
    linked=connect(c)
    homes=[]
    for j,(_,b) in enumerate(prev.word_spans(c['ids'])[:-1]):
        if (c['ws'][j].endswith('집') and c['ws'][j+1].startswith('앞')
            and c['ids'][b-2:b+1]==[47,2,21]):
            linked['ids'][b-2:b]=[47,2]
            homes.append(b-1)
            if j not in linked['attached']:linked['attached'].append(j)
    return dict(linked,homes=homes)

def closure(w,c,x,d,speed,seed,o):
    # Separate the lip closure from the following onset without a phrase break.
    ids=c['ids']
    alt=ids.copy()
    for i in c['homes']:alt[i]=o.get('cue',50)
    guide=prev.style(w,np.concatenate(list(prev.encode(w,alt))),c,seed,o)
    for i in c['homes']:
        mix=o.get('pausecue',.9)*np.array([.26,.68,1.,1.,1.,.45,.12])[:,None]
        x[i-3:i+4]+=mix[:len(x)-i+3]*(guide[i-3:i+4]-x[i-3:i+4])
        long=len(ids)>25
        d[i-2]=max(d[i-2],round(o.get('ivowel',7 if long else 8)/speed))
        d[i-1]=max(1,round(o.get('stop',4 if long else 5)/speed))
        d[i]=max(1,round(o.get('release',2 if long else 3)/speed))
        if ids[i+2]==19:d[i+2]=min(d[i+2],max(1,round(7/speed)))

def acoustic(w,c,speed,seed,o,trace=None):
    runs=patterns(c)
    if not runs and not c['homes'] and (enumeration(c['ids']) or not any(q in ROUND for q in c['ids'])):
        yield from original(w,c,speed,seed,o,trace)
        return
    yield from smooth_motion(decode(w,c,speed,seed,o,trace,runs),o)

def decode(w,c,speed,seed,o,trace,runs):
    x,d,pauses,joins=shape(w,c,speed,seed,o)
    if c['homes']:closure(w,c,x,d,speed,seed,o)
    ids=c['ids']
    items,cuts=prepare(c,d,runs,speed,o)
    motions=timing(ids,d,speed,items,o)
    normal=[i for i in joins if i not in items and not (ids[i] in LABIAL and i in motions)]
    if trace is not None:
        trace.append(dict(words=c['ws'],role=c['kind'],mood=c['style'],prior=c['background'],request=c['request'],
                          focus=c['focus'].tolist(),durations=d.tolist(),spans=prev.word_spans(ids),
                          pauses=pauses,joins=normal,vowel_runs=runs))
    dp,dv,mask=modify(c,d,pauses,normal,speed,o)
    idx,loc=p._regulate(d,0)
    idx=np.asarray(idx)
    offsets=np.r_[0,d.cumsum()]
    o['rails']=guide(ids,d,offsets,motions,speed,items,o)
    atten,depth,tilt=phrasing(ids,d,offsets,motions,speed,items,o)
    is_list=False
    contour=np.ones(len(idx),'f')
    for i,entry in items.items():
        if not entry[-1] or i==0 or ids[i-1]!=2 or i-2 not in items:continue
        middle=offsets[i]-.45*d[i-1]
        left=max(0,int(middle-5/speed))
        right=min(len(idx),int(middle+6/speed))
        t=(np.arange(left,right)+.5-middle)*speed
        contour[left:right]*=1-.26*np.exp(-(t/1.9)**2)
    for a,b,unit,mode in runs:
        if mode not in ('split','spaced','single'):continue
        for sign,j in ((1,a),(-1,b)):
            edge=offsets[j]
            width=round(4/speed)
            sl=slice(max(0,edge-width),edge+width)
            t=(np.arange(sl.start,min(sl.stop,len(idx)))+.5-edge)*speed*sign
            taper=np.clip((t+1.8)/4.75,0,1)
            if j==b and b==len(ids)-1:continue
            # Ease into the vowel, especially after an unvoiced margin.
            contour[sl]*=1-o.get('edge',.35 if items[a][-1] else .34)*(1-taper*taper*(3-2*taper))*np.clip((t+3.5)/1.9,0,1)
    for i,amp in cuts:
        b=offsets[i]
        span=round(6/speed)
        r=slice(max(0,b-span),b+span)
        t=(np.arange(len(idx))[r]+.5-b)*speed
        notch=np.exp(-((t+.28)/(1.35+o.get('width',1.2)*amp))**2)
        contour[r]*=np.exp(-o.get('gate',2.24)*amp*notch)
        mask[r]+=amp*notch*.40
        dp[r]+=(.15*amp)*(np.exp(-((t-3.7)/2.8)**2)-notch)
    if cuts or (contour<1).any():o['isolated']=contour
    cache=None
    rng=np.random.default_rng(seed+601)
    for start in range(0,len(idx),40):
        k=min(40,len(idx)-start)
        sl=slice(start,start+k+16)
        y=p._linear(w,'pred.adapt',np.concatenate((x[idx[sl]],loc[sl]),axis=1))
        y,cache=p._attention(w,'pred.dec',y,cache,start,k,4,122)
        f=p._linear(w,'pred.out.1',p._norm(w,'pred.out.0',y[:k]))
        if o['anchor']:formants(f,c['ids'],d,idx,start,offsets,o['anchor'],is_list)
        region=slice(start,start+k)
        f[:,0]+=rng.normal(0,o['jitter']/.24702926,k)+dp[region]
        f[:,1]-=o['air']+mask[region]
        f[:,87]+=dv[region]
        for i in c['homes']:
            for h,curve in ((i-2,28),(i+1,29)):
                take=np.flatnonzero(idx[region]==h)
                u=(take+start-offsets[h]+.5)/d[h]
                z=np.interp(u,GRID,np.arange(7))
                j=z.astype(int)
                ref=M[curve,j]+(z-j)[:,None]*(M[curve,j+1]-M[curve,j])
                amount=.21+.63*(u if curve==28 else 1-u)
                f[take,3:30]+=o.get('coda',.85)*amount[:,None]*(ref-f[take,3:30])
                if curve==28:
                    contrast=M[28]-M[30]
                    gap=contrast[j]+(z-j)[:,None]*(contrast[j+1]-contrast[j])
                    f[take,3:30]+=o.get('labial',1.93)*u[:,None]*gap
                    f[take,0]-=o.get('fall',.44)*u
                    f[take,87]+=o.get('strong',.49)*u*u
            t=(np.arange(start,start+k)+.5-offsets[i+1])*speed
            a=(t>=-2)&(idx[region]<=i+1)
            v=np.exp(-((t-.15)/2.4)**2)
            f[a,3:30]+=o.get('begin',.76)*v[a,None]*(.75*M[0,3]+.25*M[4,3]-f[a,3:30])
            f[a,1]+=o.get('vuv',.90)*v[a]*(.49-f[a,1])
            f[a,87]+=o.get('ear',.8)*v[a]*(.5+.62*(t[a]-1).clip(-3,0)-f[a,87])
            f[:,0]+=o.get('down',.5 if len(ids)>25 else .8)*np.exp(-((t-2)/6)**2)*(-.5-f[:,0])
        apply(f,start,idx,offsets,d,items,ids,speed,o)
        before=f.copy()
        transform(f,start,idx,offsets,d,ids,speed,motions,o)
        f[:,0]+=o.get('arc',.32)*atten[region]*(-.03-f[:,0])+o.get('lift',.58)*tilt[region]
        f[:,87]-=o.get('dip',.44)*depth[region]
        yield f,before,start+k==len(idx)

def chunks(pred,wave,ref,text,speed=1.,context='',trace=None,**params):
    if not np.isfinite(speed) or speed<=0:raise ValueError('speed')
    gap=0.
    for c in prev.plan(re.sub('집(?=앞)','집 ',text),context):
        c=articulate(c,params.get('mark',' '))
        c=places(c)
        opts=settings(c)
        if enumeration(c['ids']) and not patterns(c):opts.update(mix=.39,noise=.61,air=.028,soften=.8,shelf=.19)
        opts.update(mask=.32,tone=.74,diffuse=.43,adapt=.80,smooth=.65)
        opts['pitch']*=.99
        opts['spread']*=1.075
        opts['mix']*=.80
        opts['contrast']*=1.023
        opts.update(melody=.69,timing=1.,peaks=.32,body=1.19,deair=.21,low=.65,steady=.68)
        opts.update(swing=1.38,tune=.53,pull_f0=.19,gate=1.98)
        opts['pitch']*=1.047
        opts['jitter']*=.66
        opts['spread']*=.91
        opts['smooth']=.62
        opts['diffuse']=.19
        opts['mask']=.21
        opts['mix']*=.89
        # Between sentences, leave room for a reset. Ease off on the closing thought.
        if c['more']:
            opts['gap']+=.087+.006*min(12,len(c['ws']))
        if c['index'] and not c['more'] and len(c['ws'])>4:
            opts['pace']*=1.053
            opts['pitch']*=.978
        if len(c['ws'])>8:
            opts['pace']*=1.018
        if len(c['ws'])<5:
            opts['melody']*=.68

        opts.update({'low': 0.21, 'clean': 1.03, 'peaks': 0.0, 'mask': 0.08, 'deair': 0.1, 'body': 0.56, 'adapt': 0.56, 'diffuse': 0.12, 'tone': 0.74, 'motion': 1.8})
        opts.update({'reach': 0.91, 'lively': 0.96, 'shimmer': 1.42, 'spreadh': 0.8, 'easeh': 1.65, 'motion': 1.71, 'low': 0.125, 'diffuse': 0.1, 'mask': 0.12})
        opts.update(params)
        if gap:yield np.zeros(int(gap*24000/speed),'f')
        q=c['kind'] in ('open','check','confirm','offer','choice')
        gap=opts['gap']+(.140 if q else .057 if len(c['ws'])>6 else .028)
        seed=31+137*c['index']
        gen=prev.Generator(wave,seed)
        gen.opt=opts
        eq=prev.Brightness(opts['shelf'])
        balance=Shape(wave,seed,opts['soften'],opts['clean']) if opts['balance'] else None
        if balance is not None:
            balance.options=opts
            balance.cursor=0
        first=True
        emitted=0
        raw=acoustic(pred,c,speed,seed,opts,trace)
        improved=prev.improve(raw,ref,seed+235,**opts)
        from v17.phrase import steady
        for f,final in steady(transition(improved,opts),opts):
            y=gen.push(f,final)
            if balance is not None:y=balance.push(y,f,final)
            if not len(y):continue
            y=eq(y)
            if 'isolated' in opts:
                shape=opts['isolated']
                y*=np.interp((np.arange(len(y))+emitted-7)/300-.5,np.arange(len(shape)),shape)
            emitted+=len(y)
            edge=min(240,len(y))
            if first:
                y[:edge]*=np.linspace(0,1,edge)
                first=False
            if final:y[-edge:]*=np.linspace(1,0,edge)
            yield y

def synth(pred,wave,ref,text,speed=1.,context='',**opts):
    y=np.concatenate(list(chunks(pred,wave,ref,text,speed,context,**opts)))
    return y*min(1.,.955/max(.001,float(abs(y).max())))
def apply(f,start,idx,offsets,d,items,ids,speed,o):
    indices=idx[start:start+len(f)]
    for i in np.unique(indices):
        if ids[i]<=2 and i+1 in items and ids[i+1] in (29,34):
            a,b,unit,pos,mode,pair,beat=items[i+1]
            if (beat or pair==23) and not pos and i+1==a:
                # Carry a little voicing over the short joins; ease in at utterance onset.
                sel=np.flatnonzero(indices==i)
                t=(sel+start-offsets[a]+.5)*speed
                level=(.17+.64*t if i==0 else .13+.31*t)
                weight=o.get('link',.68)*np.exp(-(t/1.62)**2)
                ref=M[27 if ids[a]==29 else 13,3]
                f[sel,3:30]+=weight[:,None]*(ref-f[sel,3:30])
                f[sel,1]+=weight*(.49-f[sel,1])
                f[sel,87]+=weight*(level-f[sel,87])
        if i not in items:continue
        a,b,unit,pos,mode,pair,beat=items[i]
        sel=np.flatnonzero(indices==i)
        u=(sel+start-offsets[i]+.5)/d[i]
        q=ids[i]
        # Use a held vowel body at independent boundaries, paired curves inside words.
        z=np.interp(u,GRID,np.arange(7))
        left=z.astype(int)
        r=(z-left)[:,None]
        tab=M[q-21]
        center=tab[2:5].mean(0)
        target=.38*(tab[left]*(1-r)+tab[left+1]*r)+.62*center
        if pair is not None:
            path=M[pair+int(q in (38,41))]
            paired=path[left]*(1-r)+path[left+1]*r
            target+=o.get('joint',.30 if pair==23 and q==29 else .59)*(paired-target)
        if q in GLIDE:
            src=M[20,3];dest=M[GLIDE[q]-21,3]
            slope=np.clip((u[:,None]-o.get('lead',.05))/o.get('glide',.31),0,1)
            slope=slope*slope*(3-2*slope)
            curve=src+(dest-src)*slope
            target+=o.get('glide_mix',.89)*(curve-target)
        if q in (29,34,38):
            v=M[8,3]-M[13,3]
            if q==29:
                target+=o.get('open',1.65 if pair==23 else .8)*v+.12*(M[4,3]-M[8,3])
                if pair==23:
                    ref=M[27,2:5].mean(0)+.17*(M[4,3]-M[8,3])
                    target+=o.get('learned',.52)*(1-u[:,None]**4)*(ref-target)
                    low=np.clip(.6-f[sel,0]*.7,.15,1)
                    target+=o.get('bell',1.)*(low*(1-u**3))[:,None]*BELL
            else:
                body=slope if q==38 else 1.
                target+=body*o.get('rounding',.16)*((M[13,3]-M[18,3])+.68*(M[8,3]-M[13,3]))
        if mode=='word' and q==30 and i-a==2 and ids[a:a+2]==[29,41]:
            ramp=np.clip((u[:,None]-.10)/.36,0,1)
            target+=o.get('wa',1.28)*(M[13,3]*(1-ramp)+M[0,3]*ramp-target)
        if mode=='word':
            if pair==23 and q==29:
                amount=o.get('word',.84)*(.38+.62*np.sin(np.pi*u[:,None])**.6)
            else:amount=.48*np.sin(np.pi*u[:,None])**.6
        else:
            amount=o.get('pull',.75 if pair==23 and q==29 else .66)
        f[sel,3:30]+=amount*(target-f[sel,3:30])
        if mode=='word':continue
        # Keep the network's intonation, but avoid runaway pitch in an unfamiliar long sequence.
        rank=(i-a+u)/(b-a)
        pitch=-.28+.36*np.sin(np.pi*rank)-.40*rank+.34*np.sin(np.pi*(pos+u)/unit)
        if i==a:pitch-=.32*np.exp(-(u/.30)**2)
        if i==b-1:pitch-=.33*u**2
        f[sel,0]+=o.get('pull_f0',.26)*(pitch-f[sel,0])
        env=.76+.08*np.sin(np.pi*u)-.10*rank
        keep=np.ones(len(sel))
        if i==a:keep*=np.clip(u/.34,0,1)
        if i==b-1:keep*=np.clip((1-u)/.40,0,1)
        f[sel,87]+=.60*keep*(env-f[sel,87])
        f[sel,1]+=.54*keep*(.55-f[sel,1])
        if beat:
            phase,first,last,reset,end=beat
            loc=(pos+u)/unit
            arch=np.sin(np.pi*phase)
            # The pitch accent spans the utterance, not each copy of the word.
            lift=.5-.5*np.cos(np.pi*loc)
            pitch=-.36*phase+.19*arch
            pitch+=(-.36+.94*lift) if first else (.32-.41*lift)
            pitch+=.37*reset+.28*end*lift-.38*last*lift
            if last and ids[b]==49:pitch+=1.22*lift
            shape=.65+.35*np.sin(np.pi*loc)
            f[sel,0]+=o.get('tune',.66)*shape*(pitch-f[sel,0])
            f[sel,87]+=shape*(.065*first-.15*arch-.07*last+.08*reset)
            if pos==0 and q in (29,34) and ids[i-1]<=2:
                # Voice onset should have its vowel colour before it gets loud.
                t=(sel+start-offsets[i]+.5)*speed
                v=np.exp(-((t-.15)/2.2)**2)
                f[sel,3:30]+=o.get('soft',.47)*v[:,None]*(target-f[sel,3:30])
                f[sel,1]+=o.get('soft',.47)*v*(.37-f[sel,1])
                f[sel,87]+=o.get('soft',.47)*v*(.25-f[sel,87])

# Phone indices are those of the frozen Korean frontend. Each triplet gives
# the learned motion index, nucleus phone and proportion of the labial onset.
LABIAL={30:(33,21,.39),31:(34,26,.40),32:(34,26,.40),36:(34,26,.40),
        35:(35,25,.39),37:(36,41,.43)}
ROUND={20,29,34,38,*LABIAL}
def vowel(q):return 21<=q<=41
def timing(ids,d,speed,items,o):
    plan={}
    for i in range(1,len(ids)-1):
        q=ids[i]
        if q not in ROUND:continue
        left,right=ids[i-1],ids[i+1]
        after=vowel(left) or (left==2 and i>1 and vowel(ids[i-2]))
        bare=after or left<=2 or left>=42
        adjacent=vowel(left) or vowel(right)
        if q==20:
            if not vowel(left) or not vowel(right):continue
            lab=right in ROUND
            strength=1 if lab else o.get('hiatus',.32)
            d[i]=max(d[i],round((o.get('hlen',5.8) if lab else 3.1)/speed))
        elif q in LABIAL:
            if not bare and left not in (5,8,9,10):continue
            strength=(1. if vowel(left) else .68 if after else .45) if bare else .32
            if q==37:strength=.66 if bare else .28
            if q in (31,32,36):
                if left in (22,24,26,28,41):strength*=.45
                if left in (5,8,9,10):strength=.7
            if left in (34,38) and q!=30:strength*=.39
            if q in (30,35) and right==13:strength*=.40
            # Lengthen short glides only after a vowel where /w/ could merge.
            if vowel(left) and left not in (34,38):
                d[i]=max(d[i],round(9/speed))
                if i>1 and vowel(ids[i-2]) and i not in items:
                    if d[i-1]*speed>=10:d[i-1]=max(1,d[i-1]-max(1,round(1.7/speed)))
        elif q==38:
            if not adjacent and not after:continue
            strength=(.86 if bare else .28) if left!=34 or i in items else .54
            if bare and vowel(right):d[i]=max(d[i],round(10/speed))
        else:
            if not bare and left!=20:continue
            strength=1 if adjacent or left==20 else .71 if q==34 else .52
            if left==20 or (bare and vowel(right)):
                d[i]=max(d[i],round((8.7 if left==20 else 9)/speed))
        if q in LABIAL and vowel(left):
            # Leave time for the complete /w/ excursion at the onset.
            d[i]=max(d[i],round((9.4 if left in (21,23) and q==30 else o.get('window',11.25))/speed))
            if q in (31,32,36) and left in (21,23,25,27):
                d[i-1]=max(d[i-1],round(o.get('openlen',11)/speed))
        if q in (34,38) and i in items and items[i][4]=='word' and d[i]*speed>13.9:
            d[i]=max(1,round(d[i]*.90))
        if i in items and items[i][4]!='word':strength*=.37
        plan[i]=strength
    return plan

def path(curve,u):
    z=np.interp(u,GRID,np.arange(7))
    j=np.minimum(z.astype(int),5)
    return curve[j]+(z-j)[:,None]*(curve[j+1]-curve[j])

def ease(v):
    x=np.clip(v,0,1)
    return x*x*(3-2*x)

U=M[32,2:5].mean(0)+.22*(M[32,3]-M[18,3])
O=M[31,2:5].mean(0)+.6*(M[8,3]-M[13,3])+.10*(M[4,3]-M[8,3])
I=M[20,3]
# Low-mid prominence and reduced front resonance for a rounded /u/.
BACK=np.array([14,58,30,-79,-101,-32,49,52,31,0,-24,-51,-34,10,29,11,-6,-4,6,7,0,-4,-2,1,2,0,-1],'f')*.01
OPEN=np.array([4,0,-20,-53,-55,-34,6,32,40,13,8,21,27,16,-8,-17,-10,2,7,6,3,2,2,0,-2,-2,-1],'f')*.01
HC=[1,2,50,51,52,53,54,87]

def margin(x,j):
    plane=GATES[j]
    return x@plane[:-1]+plane[-1]

def transform(f,start,idx,offsets,d,ids,speed,plan,o):
    back=U+o.get('back',1.54)*BACK
    mid=O+o.get('mouth',1.02)*OPEN
    loc=idx[start:start+len(f)]
    for i in np.unique(loc):
        if i not in plan:continue
        sel=np.flatnonzero(loc==i)
        q=ids[i]
        left,right=ids[i-1],ids[i+1]
        s=plan[i]
        if q in (29,34) and left==1:
            s*=o.get('beginning',.74)
        t=sel+start-offsets[i]+.5
        u=t/d[i]
        arch=np.sin(np.pi*u)**.68
        if q==20:
            key=int(right not in ROUND)
            weight=(o.get('h',1.0)*s*(.3+.70*arch))[:,None]
            dest=path(H[key],.18+.48*u)
            dest[:,-1]=o.get('hlevel',-.04)+.16*u
            dest[:,1]=o.get('htone',-.14)
            dest[:,0]=o.get('hvoice',-.97)
            f[np.ix_(sel,HC)]+=weight*(dest-f[np.ix_(sel,HC)])
            target=path(M[38+key],.16+.58*u)
            guide=back if right==34 else mid if right==29 else M[right-21,3]
            target+=o.get('hv',.40)*(guide-target)
        elif q in LABIAL:
            curve,dest,duration=LABIAL[q]
            # Enforce a short rounded opening then relax smoothly into the
            # predicted vowel. The release can never take more than ~75 ms.
            phase=t/np.minimum(d[i],13./speed)
            hold=o.get('whold',.18) if q==37 else o.get('hold',.155)
            if curve==34:hold=o.get('wehold',.175)
            release=ease((phase-hold)/(duration*(o.get('wespan',1.04) if curve==34 else o.get('span',1.09))))
            z=release[:,None]
            learned=path(M[curve],u)
            nucleus=M[dest-21,3]
            rounded=U+(.82 if q==37 else .63)*(back-U)
            if curve==34:rounded+=o.get('we_open',.35)*(mid-rounded)
            transition=rounded+z*(nucleus-rounded)
            target=learned+(.94-.40*z)*(transition-learned)
            weight=(o.get('w',1.04)*s*(.95+.04*arch-.54*release)*(1-.80*ease((u-.60)/.40)))[:,None]
            f[sel,87]-=s*o.get('wdip',.035)*np.exp(-((phase-.08)/.19)**2)
            f[sel,1]+=.57*s*(1-release)*(.53-f[sel,1])
        elif q==38:
            z=ease((u-.12)/.36)[:,None]
            target=.30*path(M[37],u)+.70*((1-z)*I+z*back)
            weight=(o.get('yu',.82)*s*(.67+.33*arch))[:,None]
            f[sel,87]-=.23*s*np.exp(-(u/.21)**2)
            f[sel,1]+=.30*s*(.53-f[sel,1])
        else:
            if q==29:
                low=np.clip(.7-f[sel,0]*.78,.14,1)
                target=.24*path(M[31],u)+.76*mid+o.get('obell',1.65)*low[:,None]*BELL
                gain=o.get('oo',.66)
            else:
                target=.24*path(M[32],u)+.76*back
                gain=o.get('uu',.88)
            weight=(gain*s*(.38+.62*arch))[:,None]
        if q in LABIAL or q in (29,34):
            # Back off where the model already produced a clear rounded
            # sound. Preserve the natural unrounding into the next nucleus.
            plane=curve-33 if q in LABIAL else (4 if q==29 else 5)
            confidence=ease((margin(f[sel,3:30],plane)-.42)/.76)
            weight*=1-o.get('safe',.52)*confidence[:,None]
        f[sel,3:30]+=weight*(target-f[sel,3:30])
        if q in (29,34) and (left<=2 or left==20):
            weight=o.get('rise',.025)*np.exp(-(u/.24)**2)
            f[sel,3:30]+=weight[:,None]*(target-f[sel,3:30])

def phrasing(ids,d,offsets,plan,speed,items,o):
    # Bend the pitch and amplitude over a vowel cluster as one phrase,
    # including a neighbouring unstressed glide. Keep the utterance's accent.
    n=offsets[-1]
    curve=np.zeros(n,'f')
    depth=np.zeros(n,'f')
    tilt=np.zeros(n,'f')
    for i in plan:
        left,q,right=ids[i-1:i+2]
        if i in items and items[i][4]!='word':continue
        if q==20:continue
        join=vowel(left) or (left==2 and i>1 and vowel(ids[i-2]))
        if plan[i]<.5 or (not join and not vowel(right) and left!=20):continue
        a,b=offsets[i:i+2]
        span=round(15/speed)
        seg=slice(max(0,a-span),min(n,b+span))
        t=(np.arange(seg.start,seg.stop)+.5-a)*speed
        edge=np.maximum(-t,t-d[i]*speed)
        curve[seg]=np.maximum(curve[seg],np.exp(-(edge.clip(0)/8.5)**2))
        if join and q not in LABIAL:
            # Shorten voiced overlap without a hard glottal closure.
            dip=np.exp(-((t+.55)/(1.49 if left!=2 else 1.96))**2)
            depth[seg]+=dip*(.78 if left==2 or i in items else .38)
            tilt[seg]+=.16*np.exp(-((t-3.7)/3.8)**2)-.15*dip
        if q==34 and left==20:
            depth[seg]-=.23*np.exp(-((t-3.7)/3.4)**2)
    return curve,depth,tilt

def blend_delta(frames,delta,strength):
    # Crossfade only the additional motion. Do not blur the speaker's stops
    # and fricatives. The short symmetric kernel spans five 12.5 ms frames.
    y=np.lib.stride_tricks.sliding_window_view(delta,5,axis=0)
    smoothed=y@np.array([.095,.24,.33,.24,.095],'f')
    frames+=strength*(smoothed-delta[2:-2])
    return frames

def smooth_motion(source,o):
    # Retain two frames of history and reserve the last two until the next block.
    pending=np.empty((0,88),'f')
    delta=np.zeros((2,88),'f')
    strength=o.get('blur',.80)
    for block,before,final in source:
        pending=np.concatenate((pending,block))
        delta=np.concatenate((delta,block-before))
        if final:delta=np.pad(delta,((0,2),(0,0)),mode='edge')
        count=len(delta)-4
        if count<1:continue
        yield blend_delta(pending[:count],delta,strength),final
        pending=pending[count:].copy()
        delta=delta[count:].copy()


# Pre-plan time-local articulatory envelopes on the 80 Hz clock.
# No syllables or complete words are looked up here.
LINK=np.frombuffer(asset('links.bin'),'i1').reshape(7,13,36).astype('f')/42
def guide(ids,d,offsets,plan,speed,items,o):
    rails=np.zeros((offsets[-1],14),'f')
    for i,s in plan.items():
        prev_,q,nxt=ids[i-1:i+2]
        a,b=offsets[i:i+2]
        area=slice(max(0,a-round(30/speed)),min(len(rails),b+round(14/speed)))
        y=rails[area]
        t=(np.arange(area.start,area.stop)+.5-a)*speed
        u=t/(d[i]*speed)
        sel=-1
        if q in LABIAL and vowel(prev_):
            if q==30 and prev_ not in (29,33,34,38):sel=1 if prev_ in (22,26,28,37,39,40,41) else 0
            if q in (31,32,36):sel=2
            if q==35:sel=3
            if q==37:sel=6
        elif q==38 and prev_==34:sel=4
        elif q==34 and prev_==20:sel=5
        if sel>=0:
            spread=min(d[i-1]*speed*.75,6.)
            tail=min(d[i]*speed*.75,7.)
            v=t-(.75 if sel in (2,6) else 0)
            shift=np.where(v<0,5*v/spread,7*v/tail)
            focus=np.clip(1-(np.abs(shift)/np.where(v<0,5,7))**2,0,1)
            if sel in (4,5):focus*=ease((shift+1)/4)
            if sel==2:focus*=ease((shift+2)/4)
            chosen=focus>y[:,8]
            y[chosen,8]=focus[chosen]
            y[chosen,9]=shift[chosen]+5
            y[chosen,10]=sel
        if q in LABIAL and (vowel(prev_) or prev_<=2):
            if prev_==2 and s<=.5:continue
            amt=1. if vowel(prev_) else .65
            if q==30 and prev_ in (21,23,30):
                # Identical open nuclei need a short, shallower labial gesture.
                field=np.exp(-((t-.6)/4.3)**2)
                y[:,12]=np.maximum(y[:,12],field)
                taper=ease((t+8)/10)*(1-ease((t-10)/10))
                y[:,13]+=taper*(t+1)/12
            if q==37:amt*=.72
            if q in (31,32,36):amt*=o.get('weamt',.84)
            if prev_ in (34,38) and q!=30:amt*=.54
            # Begin rounding before the nominal /w/ boundary.
            anticip=1.9 if vowel(prev_) else .9
            dur=np.clip(d[i]*speed,7,15)
            start=dur*o.get('land',.14)
            end=dur*o.get('release',.51)
            env=ease((t+anticip)/(anticip+.7))*(1-ease((t-start)/(end-start)))
            if q in (31,32,36):
                if prev_ in (21,23):
                    y[:,11]=np.maximum(y[:,11],ease((t+min(6,d[i-1]*speed*.6))/3.5)*(1-ease((t+.94)/2.1)))
                shift_w=o.get('delay',0.76)
                env=ease((t+1.6-shift_w)/2.3)*(1-ease((t-o.get('we',2.62)-shift_w)/3.45))
                strength=amt*np.exp(-((t+.25)/1.66)**2)
                y[:,6]=np.maximum(y[:,6],o.get('valley',1.33)*strength)
            y[:,0]=np.maximum(y[:,0],amt*env)
            if q in (31,32,36):y[:,1]=np.maximum(y[:,1],amt*env)
            if not vowel(prev_):continue
            # One accent across this cluster. Include the voiced rise before it.
            win=amt*ease((t+22)/10)*(1-ease((t-5)/8))
            y[:,2]=np.maximum(y[:,2],win)
            y[:,3]=np.maximum(y[:,3],amt*np.exp(-((t-.9)/4.4)**2))
            y[:,6]=np.maximum(y[:,6],amt*np.exp(-((t+.20)/2.45)**2))
        elif q==20:
            if nxt in (34,29):
                y[:,4]=np.maximum(y[:,4],ease((u+.21)/.57)*(1-ease((u-.62)/.66)))
                y[:,2]=np.maximum(y[:,2],.48*np.exp(-((t-5)/10)**2))
        elif q in (34,38):
            focus=1 if prev_==20 or vowel(prev_) or vowel(nxt) else .13
            if q==38 and prev_!=34 and not vowel(nxt):focus*=.28
            if q==34 and nxt in (30,38):focus*=o.get('twou',0.69)
            if i in items and items[i][4]!='word':focus*=.6
            if q==38:
                y[:,7]=np.maximum(y[:,7],max(s,.88)*ease((u+.05)/.15)*(1-ease((u-.19)/.23)))
                onset=ease((u-.23)/.27)
            else:
                onset=ease((u+.1)/.31)
            body=onset*(1-ease((u-.79)/.32))
            y[:,5]=np.maximum(y[:,5],focus*body)
    return rails

def transition(source,o):
    # Bounded lookahead for prosody and spectral trajectories. Do not
    # smooth the entire signal or cut a glide at a decoder block boundary.
    extra=7
    buff=None
    pos=0
    for f,final in source:
        if 'rails' not in o:
            yield f,final
            continue
        buff=np.concatenate((np.repeat(f[:1],extra,0) if buff is None else buff,f))
        if final:buff=np.concatenate((buff,np.repeat(f[-1:],extra,0)))
        n=len(buff)-2*extra
        if n<=0:continue
        x=buff[extra:extra+n].copy()
        buff_win=np.lib.stride_tricks.sliding_window_view(buff,2*extra+1,axis=0)
        span=o['rails'][pos:pos+n]
        lab,front,accent,body,breath,rounding,edge,up=span[:,:8].T
        vp=np.clip(buff_win[:,1]*.465+.684,.05,1.)
        bell=np.exp(-.5*(np.arange(-extra,extra+1)/3.9)**2)
        w=bell*vp
        low=(buff_win[:,0]*w).sum(1)/w.sum(1)
        x[:,0]+=o.get('gliss',.88)*accent*(low-x[:,0])
        x[:,0]+=o.get('reg',.29)*accent*(.008-x[:,0])
        e=buff_win[:,87]
        local=e[:,3:-3].mean(1)
        x[:,87]+=body*o.get('leveler',.60)*np.clip(local-x[:,87],-.28,.54)
        x[:,87]-=o.get('waist',.30)*edge
        same=span[:,12]
        x[:,0]-=o.get('slope',.265)*span[:,13]
        x[:,87]+=o.get('fill',0.113)*same
        # Use a short, clearly rounded portion before the open nucleus.
        # Guide all three movements separately from their amplitude.
        rim=U+o.get('dark',1.04)*BACK
        lip=(rim-front[:,None]*o.get('front',0.48)*(rim-O))
        x[:,3:30]+=o.get('pin',.75)*(lab*(1-same*o.get('reduce',0.52)))[:,None]*(lip-x[:,3:30])
        x[:,3:30]+=o.get('pin_u',0.41)*rounding[:,None]*(rim-x[:,3:30])
        x[:,3:30]+=o.get('pin_i',.68)*up[:,None]*(I-x[:,3:30])
        x[:,1]+=o.get('voiced',.75)*lab*(.61-x[:,1])
        x[:,1]+=o.get('aspire',.81)*breath*(-1.46-x[:,1])
        x[:,87]+=breath*o.get('hgain',0.1)
        x[:,50:55]+=breath[:,None]*.72*(np.array([1.4,1.05,.81,.53,.37])-x[:,50:55])
        # Interpolate measured spectral motion across both phonemes.
        amt,z,kind=span[:,8:11].T
        k=kind.astype(int)
        j=z.astype(int).clip(0,11)
        target=LINK[k,j]+(z-j)[:,None]*(LINK[k,j+1]-LINK[k,j])
        factors=np.array([.71,.64,.43,.47,.31,.36,.50])
        alpha=o.get('native',1.)*amt*factors[k]
        x[:,3:39]+=alpha[:,None]*(target-x[:,3:39])
        open_v=span[:,11]
        x[:,3:30]+=o.get('preopen',0.74)*open_v[:,None]*(M[0,3]-x[:,3:30])
        x[:,3:30]+=o.get('openback',0.115)*same[:,None]*(M[0,3]-x[:,3:30])
        x[:,87]-=o.get('edgelevel',.20)*front
        pos+=n
        buff=buff[n:].copy()
        yield x,final

from v6.voice import Voice as Baseline
from v8.detect import correction

class Shape(Baseline):
    def adjust(self,spec,noise):
        o=self.options
        if 'rails' not in o:return
        rail=o['rails'][self.cursor:self.cursor+len(spec)]
        self.cursor+=len(spec)
        active=np.flatnonzero(rail[:,[0,4,5,7,12]].max(1)>0)
        if not len(active):return
        part=spec[active]
        lab,front,accent,body,breath,rounding,edge,up=rail[active,:8].T
        freq=self.freq
        def band(hz,width):
            return np.exp(-.5*((freq-hz)/width)**2)
        # Place a moving /w/ resonance between the rounded and open vowels.
        # Work on the generated harmonics rather than inserting recorded sound.
        low=band(870,168)
        back=band(1430,280)
        upper=band(2330,480)
        Ufilter=6.7*band(o.get('center',1050),188)-3.1*band(500,120)-3.1*back-2*upper
        Wfilter=5.4*low+2.4*band(1160,170)-3.8*upper-1.4*band(315,170)
        WEfilter=5.8*band(1040,210)-3.7*band(2350,410)+1.6*band(595,140)
        db=o.get('EQ_u',0.84)*rounding[:,None]*Ufilter
        db+=o.get('EQ_w',1.)*lab[:,None]*Wfilter
        db+=o.get('EQ_e',0.9)*front[:,None]*WEfilter
        db+=o.get('EQ_y',1.34)*up[:,None]*(3*band(2480,350)-2*low)
        db+=o.get('bloom',0.82)*rail[active,12:13]*(1.6*band(850,180)+4.4*band(2130,500)-1.4*band(350,205))
        # Keep level changes independent of vowel color.
        power=np.abs(part)**2
        gain=10**(db/20)
        norm=np.sqrt((power.sum(1)+1e-9)/((power*gain**2).sum(1)+1e-9))
        part*=gain*np.clip(norm[:,None],.6,1.55)
        # A slight, band-limited aspirate in /h/ between vowels.
        air=band(945,234)+.46*band(1750,390)+.24*band(3600,870)
        part+=o.get('puff',0.92)*noise[active]*breath[:,None]**1.65*air
        spec[active]=part

    # Like v6, use one OLA. Reduce the dry bins before adding the original
    # texture. The texture's spectrum and RNG are calculated on unmodified v6.
    def push(self,y,frames,final):
        z=frames[:,[0,1,50,51,52,53,54]]*self.std+self.mean
        self.pending=np.concatenate((self.pending,z))
        inputs=np.column_stack((frames[:,:23],frames[:,87]))
        self.cond=np.concatenate((self.cond,inputs)) if hasattr(self,'cond') else inputs
        self.audio=np.concatenate((self.audio,y))
        if final:self.audio=np.pad(self.audio,(0,450))
        length=(len(self.audio)-900)//300
        if length<=0:return np.empty(0,'f')
        a=self.pending[:length]
        self.pending=self.pending[length:].copy()
        xs=np.lib.stride_tricks.sliding_window_view(self.audio,1200)[::300]
        self.audio=self.audio[length*300:].copy()
        spec=np.fft.rfft(xs*self.window)
        match=equalize(spec,self.cond[:length])
        self.cond=self.cond[length:].copy()
        # Clean out-of-grid upper partials only in voiced frames. Preserve fricatives.
        hz=np.exp(a[:,:1].clip(4.7,6.15))
        v=((a[:,1:2]-.17)/.74).clip(0,1)
        filt=correction(spec,hz,a[:,1:2],amp=1.43,width=33.,floor=.09,blend=.68)
        # Require a continuous voiced region around the current frame.
        # Rapid pitch transitions smear the predicted image across harmonics.
        # In both cases, keep the original v6 signal.
        hist=getattr(self,'last',np.zeros((2,7),'f'))
        self.last=np.concatenate([hist,a])[-2:].copy()
        ctx=np.concatenate([hist,a,self.pending[:2],np.zeros((2,7),'f')])
        near=np.lib.stride_tricks.sliding_window_view(ctx[:length+4,1],5)
        stable=((near.min(1)-.48)/.38).clip(0,1)
        bend=np.abs(ctx[3:3+length,0]-ctx[1:1+length,0])
        stable*=((.096-bend)/.067).clip(0,1)
        filt*=stable[:,None]
        harmonic=np.cos((2*np.pi)*self.freq/hz)
        mask=v*(1.12-.45*a[:,5:6].clip(0,1))
        spec*=1+mask*self.clean*self.high*(harmonic-.16)
        # Add diffuse energy only where the narrow mid-band spectrum is unusually
        # periodic. The random component follows the instantaneous spectral envelope.
        p=(spec.real**2+spec.imag**2)
        mid=p[:,48:111]
        rho=(harmonic[:,48:111]*mid).sum(1,keepdims=True)/(mid.sum(1,keepdims=True)+1e-6)
        strength=np.maximum(0,rho-.55+.34*a[:,3:4].clip(0,1)).clip(0,.6)
        total=np.pad(p,((0,0),(8,8))).cumsum(axis=1,dtype=np.float64)
        envelope=((total[:,16:]-total[:,:-16])/16).astype('f')
        noise=self.rng.standard_normal((length,601,2),dtype='f').view('complex64').reshape(length,-1)
        diffuse=self.options.get("diffuse",.6)*self.soft*v*strength*self.mid
        spec*=1+v*(self.gain-1)-.39*diffuse
        spec*=1-filt
        spec+=noise*np.sqrt((.5*diffuse*envelope).clip(0))
        self.adjust(spec,noise)
        spec*=10**(self.options.get("adapt",.8)*match/20)
        # Match the broad spectrum separately for a vowel core, its edges and frication.
        freq=self.freq[None,:]
        h=freq/hz
        center=np.exp(-.5*((h-np.rint(h))*hz/(33+freq*.003))**2)
        energy=abs(spec)**2
        def band_ratio(lo,hi):
            sl=slice(lo,hi)
            return (energy[:,sl]*center[:,sl]).sum(1,keepdims=True)/(energy[:,sl].sum(1,keepdims=True)+1e-9)
        conf=((band_ratio(7,91)-.43)/.38).clip(0,1)
        voiced=v*conf
        edge=4*voiced*(1-voiced)
        boost=np.interp(freq,[0,350,640,1050,1770,2350,3300,4500,6100,8000,12000],[0,-.4,.7,0,1,0,-1.4,-.5,0,-1.7,-2.3])
        curve=voiced*boost-(edge*3.3+(1-v)*1.1)*((freq-750)/1650).clip(0,1)
        spec*=10**(self.options.get('tone',1)*curve/20)
        w=np.interp(freq,[0,500,1200,2300,3800,5400,8000],[0,.05,.43,.78,.65,.28,0])
        spec*=1-self.options.get('mask',.6)*voiced*w*(1-center)

        # Soften whistle-like upper partials only in stable, pitched vowel cores.
        envelope=np.pad(energy,((0,0),(12,13))).cumsum(1,dtype=np.float64)
        envelope=(envelope[:,25:]-envelope[:,:-25])/25
        peak=((energy/(envelope+1.e-10)-3.3)/9).clip(0,1)
        middle=np.interp(freq,[0,750,1200,2050,3400,4600,6200],[0,0,.33,.95,1,.46,0])
        spec*=1-self.options.get('peaks',.6)*voiced*middle*peak
        # Preserve moving fricatives. Balance harmonic and residual power individually.
        colour=np.interp(freq,[0,250,600,1000,1500,2200,3200,4250,5400,6800,9000],[0,-.5,.65,1.1,1.6,.55,-.25,1.2,2.6,-.3,-.7])
        spec*=10**(self.options.get('body',1.)*voiced*colour/20)

        # Leave a guard band for pitch movement. The low-order partials have
        # different leakage than those around 4 kHz.
        dist=abs(h-np.rint(h))*hz
        width=hz*.14+6+freq*(.003+.024*(1-stable[:,None]))
        away=1-np.exp(-.5*(dist/width)**4)
        low=np.interp(freq,[0,80,170,660,1050,1550,2100,3200,4500],[0,.82,1,.98,.74,.25,.1,.26,0])
        spec*=1-self.options.get('low',.73)*away*voiced*low

        # Recover short-time changes in vowel colour without changing F0 or timing.
        # Compare each critical region to its own recent level, not a fixed EQ.
        power=(abs(spec[:,:600])**2).reshape(length,24,25).sum(2)
        db=10*np.log10(power+1e-7)
        past=getattr(self,'memory',db[0].copy())
        delta=np.empty_like(db)
        for i,row in enumerate(db):
            delta[i]=row-past
            past=past+.34*delta[i]
        self.memory=past
        contrast=np.clip(delta-.42*delta[:,:2].mean(1,keepdims=True),-5,5)
        j=(freq.ravel()/500-.5).clip(0,22.999)
        k=j.astype(int)
        movement=contrast[:,k]+(contrast[:,k+1]-contrast[:,k])*(j-k)
        amt=np.interp(freq,[0,580,1250,2050,4200,5500,6900,9700],[0,0,.11,.13,.16,.21,.10,.035])
        eq=np.interp(freq,[0,1100,1800,2550,3500,4600,5700,7000,10000],[0,0,.05,-.75,-1.,-.85,-1.25,0,.12])
        curve=eq+self.options.get('motion',1.)*amt*movement*stable[:,None]
        spec*=10**(voiced*curve/20)

        # H1..H15. Enhance resonances relative to neighbouring partials,
        # preserve total level and limit correction in mixed consonant frames.
        part=np.arange(1,16)
        midbin=np.rint(hz*part/20).astype(int)
        energy=abs(spec)**2
        i=np.arange(length)
        level=10*np.log10(1.e-7+energy[i[:,None,None],midbin[:,:,None]+np.arange(-4,5)].sum(-1))
        rel=level-10*np.log10(1.e-7+energy.sum(1,keepdims=True))
        gradient=np.diff(level,axis=1)
        peak=-.5*np.diff(np.pad(gradient,((0,0),(1,1))),axis=1)
        trend=rel+[3,10,19,24,28,30,33,36,37,40,42,42,44,47,49]
        delta=.106*peak.clip(-13,13)+.061*trend.clip(-15,15)
        delta-=np.array([.45,.26,.64,.87,.95,.53,.27,.15,.22,0,.02,1.36,.4,0,0])
        delta*=self.options.get('reach',1.)
        # Suppress only sustained high harmonics in the weak formant tails.
        flat=np.empty_like(level)
        last=getattr(self,'lastrel',rel[0])
        for m,row in enumerate(rel):
            flat[m]=abs(row-last)
            last=last+.36*(row-last)
        self.lastrel=last
        held=np.clip(1-flat/10,0,1)*np.clip((-rel-17)/18,0,1)
        delta-=self.options.get('easeh',0.)*held*np.interp(part,[1,3,5,7,9,12,14],[0,0,1.4,.45,1.6,2.45,0])
        delta+=self.options.get('lively',1.)*np.interp(part,[1,2,4,6,10,12,15],[0,0,.22,.28,.54,.37,0])
        j=(h-1).clip(0,13.999)
        k=j.astype(int)
        r=(j-k)**2*(3-2*(j-k))
        db=delta[i[:,None],k]*(1-r)+delta[i[:,None],k+1]*r
        db*=voiced*(.58+.42*stable[:,None])*((15-h)/2).clip(0,1)
        db+=self.options.get('shimmer',0.)*voiced*np.interp(freq,[0,1100,1800,2400,3100,3800,5100,7000,9500],[0,0,.28,.06,1.26,.65,.93,.19,.95])
        db-=self.options.get('spreadh',0.)*voiced*away*np.clip((h-10)/5,0,1)*np.clip((7300-freq)/2200,0,1)
        boost=10**(db/20)
        spec*=boost*np.sqrt((energy.sum(1,keepdims=True)+1.e-8)/((energy*boost**2).sum(1,keepdims=True)+1.e-8))

        frames=(np.fft.irfft(spec)*self.window).astype('f')
        out=np.zeros(300*length+900,'f')
        out[:900]=self.tail
        for k in range(4):
            out[300*k:300*(k+length)]+=frames[:,300*k:300*k+300].reshape(-1)
        self.tail=out[-900:].copy()
        end=len(out)-450 if final else 300*length
        result=out[self.skip:end]
        self.skip=max(0,self.skip-end)
        if final:assert not len(self.pending)
        return result

def read_body(blob):
    params=[]
    pos=0
    for shape in [(40,48),(40,),(32,40),(32,),(24,32),(24,)]:
        n=int(np.prod(shape))
        gain=np.frombuffer(blob,'<f4',1,pos)
        params.append(np.frombuffer(blob,'i1',n,pos+4).reshape(shape).T*gain)
        pos+=4+n
    assert pos==len(blob)
    return params
BODY=read_body(asset('body.bin'))
def equalize(spec,cond):
    power=(spec[:,:600].real**2+spec[:,:600].imag**2).reshape(len(spec),24,25)
    x=np.concatenate(((10*np.log10(1.e-9+power.mean(2))+30)/20,cond),axis=1).astype('f')
    for i in (0,2,4):
        x=x@BODY[i]+BODY[i+1]
        if i<4:x=x/(1+np.exp(-x))
    db=x.clip(-5,4)
    db-=.66*db[:,:1]
    idx=(np.arange(601)/25-.48).clip(0,22.9999)
    j=idx.astype(int)
    return db[:,j]+(idx-j)*(db[:,j+1]-db[:,j])
