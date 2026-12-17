"""v6. Phrase timing before decoding, spectral balance in the audio stream."""
import numpy as np
from voice_assets import asset
import portable as p
from v5 import release as prev
from v3.phrasing import VOCAB
from v6.phrase import boundaries
from v6.voice import Voice
VOWEL=np.frombuffer(asset('vowels.bin'),dtype='i1').reshape(21,7,54).astype('f')/40
GRID=np.array([0.,.12,.28,.44,.63,.8,1.])
def connect(c):
    # A tightly attached location noun can resyllabify a preceding final
    # consonant. Preserve the original word indices, including for emphasis.
    onset={42:3,43:5,44:6,45:8,46:9,47:10}
    ids=c['ids'].copy()
    attached=[]
    for j,(a,b) in enumerate(prev.word_spans(ids)[:-1]):
        following=c['ws'][j+1]
        if (ids[b-1]==2 and ids[b-2] in onset and 21<=ids[b]<=41 and
            any(following.startswith(z) and following[len(z):] in
                ('','에','의','을','를','이','가','은','는','에서','으로','부터','까지','에도','에는','으로는')
                for z in ('앞','옆','안','아래','위'))):
            ids[b-2:b]=[2,onset[ids[b-2]]]
            attached.append(j)
    return dict(c,ids=ids,attached=attached)
def bare(ids,i):
    return 21<=ids[i]<=41 and (ids[i-1]<=2 or ids[i-1]>=49) and (ids[i+1]<=2 or ids[i+1]>=49)

def enumeration(ids):
    return len(ids)>=5 and all(bare(ids,i) for i in range(1,len(ids)-1,2)) and all(t>=49 for t in ids[2:-1:2])


def settings(c):
    o=prev.settings(c)
    o.update(soften=2.15,clean=1.52,shelf=.29,noise=.70,mix=.71,smooth=.50,
             jitter=.013,shape=1.,vowels=1.62,balance=True,anchor=1.)
    o['pitch']*=.983
    if c['index'] and not c['more'] and c['kind'] in ('polite','report','familiar','soft'):
        o['pitch']*=.988
        o['pace']*=1.015
    o['air']+=.048
    return o

def shape(w,c,speed,seed,o):
    ids=c['ids']
    spans=prev.word_spans(ids)
    x=prev.style(w,np.concatenate(list(prev.encode(w,ids))),c,seed,o)
    d=prev.durations(w,x,c,speed,o)
    cuts=boundaries(c,d,speed)
    # Existing whitespace/comma has a duration. Use it as a floor, not another pause.
    amount=o['shape']
    if not cuts and len(spans)>2 and c['ws'][0] in ('나','넌','난','저','우리','제가','내가','너도','그','저도'):
        d[spans[0][1]-1]=min(d[spans[0][1]-1],max(1,round(2/speed)))
    if amount and cuts:
        marks=ids.copy()
        weight=np.zeros(len(ids),'f')
        for j,s in cuts.items():
            i=spans[j][1]-1
            if ids[i]!=50 and s>.58:
                marks[i]=50
                ks=np.arange(max(0,i-10),min(len(ids),i+8))
                weight[ks]=np.maximum(weight[ks],np.exp(-((ks-i)/4.4)**2)*s)
        if marks!=ids:
            alt=prev.style(w,np.concatenate(list(prev.encode(w,marks))),c,seed,o)
            x+=amount*weight[:,None]*(alt-x)
        for j,(a,b) in enumerate(spans[:-1]):
            i=b-1
            s=cuts.get(j,0.)
            if s:
                dur=max(d[i],round((1+20*s*s)/speed))
                d[i]=max(1,round(d[i]+amount*(dur-d[i])))
                # Lengthen the last vowel slightly, not the following obstruent.
                for k in range(i-1,max(1,a)-1,-1):
                    if VOCAB[ids[k]][0]=='V':
                        if d[k]*speed<13:d[k]+=round(1.9*s*amount/speed)
                        break
            elif d[i]*speed>4:
                d[i]=max(1,round(d[i]+amount*(min(4/speed,d[i])-d[i])))
        # Make room by relaxing the middle of long runs instead of clipping vowels.
        if len(spans)>6:
            for j,(a,b) in enumerate(spans):
                if j not in cuts and j+1<len(spans) and j-1 not in cuts:
                    for i in range(max(1,a),b-1):
                        if d[i]*speed>=10 and VOCAB[ids[i]][0]=='V':
                            d[i]-=min(d[i]-1,round(.85*amount/speed))
    joins=[]
    for i in range(2,len(ids)-1):
        if VOCAB[ids[i]][0]!='V' or VOCAB[ids[i-1]][0]!='V':continue
        if ids[i]==ids[i-1]:continue
        joins.append(i)
        if i<5 or d[i]*speed<=10:
            d[i]+=round(min(2,max(0,10-d[i]*speed))*o['vowels']/speed)
    if enumeration(ids) and o['anchor']:
        for i in range(1,len(ids)-1,2):
            d[i]=round((19+int(ids[i] in (23,27,33,38))*3+int(i==len(ids)-2)*2)/speed)
            if i+1<len(ids)-1:d[i+1]=max(d[i+1],round(14/speed))
    for j in c.get('attached',()):
        d[spans[j][1]-1]=1
    from v17.phrase import tempo
    if not enumeration(ids):tempo(c,spans,d,cuts,speed,o)
    return x,d.clip(1),cuts,joins

def formants(f,ids,d,idx,start,offsets,amount,is_list):
    # Normalized progress inside each phone. Only pull the spectral shape, not
    # a recorded speaker waveform or the fundamental of the training example.
    loc=idx[start:start+len(f)]
    t=np.asarray(ids)[loc]
    ii=np.flatnonzero((t>=21)&(t<=41))
    if is_list:
        f[(t<=2)|(t>=49),87]=-3.05
        f[(t<=2)|(t>=49),1]=-1.42
    if not len(ii):return
    j=loc[ii]
    q=t[ii]
    u=(ii+start-offsets[j]+.5)/d[j]
    r=np.interp(u,GRID,np.arange(7))
    left=r.astype(int)
    a=(r-left)[:,None]
    target=VOWEL[q-21,left]*(1-a)+VOWEL[q-21,left+1]*a
    if is_list:
        # The two outer training knots can carry the preceding stop or following
        # final consonant. A vowel read alone has neither neighbour.
        target=.19*target+.81*VOWEL[q-21,3]
    phones=np.asarray(ids)
    prev=phones[j-1]
    next_=phones[j+1]
    pair=((prev>=21)&(prev<=41))|((next_>=21)&(next_<=41))
    vk=((q==23)|(q==27)|(q==33)|(q==38))&((prev<=2)|(prev>=21))
    if vk.any():
        # /j/ glide followed by a monophthong. Help rare /ju/ and /jo/ stay distinct.
        dest=np.select([q==23,q==27,q==33,q==38],[21,25,29,34],21)
        mix=np.clip((u-.11)/.30,0,1)[:,None]
        curve=VOWEL[20,3]*(1-mix)+VOWEL[dest-21,3]*mix
        ratio=.88 if is_list else .59
        target[vk]=target[vk]*(1-ratio)+curve[vk]*ratio
    taper=np.sin(np.pi*u)**.69
    blend=amount*(.035+.25*pair+.18*vk)*taper
    if is_list:
        blend=np.clip((.93-.22*taper)*amount,0,.97)
        f[ii,0]=.28*f[ii,0]+.72*(.49+.28*np.sin(np.pi*u)-.58*u-.28*j/len(ids))
        ramp=np.minimum(1,np.minimum(u/.25,(1-u)/.43))
        f[ii,87]=f[ii,87]*.24+.76*(.50+.23*taper-.30*u)+np.log(ramp)*1.09
        f[ii,1]=f[ii,1]*.1+.90*target[:,0]-.22*(1-ramp)
    f[ii,3:55]+=blend[:,None]*(target[:,2:54]-f[ii,3:55])

def modify(c,d,cuts,joins,speed,o):
    dp,dv=prev.contour(c,d,speed,o)
    mask=np.zeros(len(dp),'f')
    time=np.arange(len(dp))+.5
    indices=np.r_[0,d.cumsum()]
    spans=prev.word_spans(c['ids'])
    for k in joins:
        u=(time-indices[k])*speed
        # Mark the nucleus of the second vowel without inserting a glottal stop.
        weight=o['vowels']*(.42 if k+1==len(d)-1 else 1.)
        dip=np.exp(-((u+.35)/2.05)**2)*weight
        dv-=.215*dip
        mask+=.23*dip
        dp+=.48*(np.exp(-((u-3.2)/3.1)**2)*weight-dip)/prev.ST
    if cuts and o['shape']:
        start=indices[1]
        last=0.
        for j,s in [*cuts.items(),(len(spans)-1,0.)]:
            a,b=spans[j]
            end=indices[b-1]
            length=max(1,end-start)
            u=((time[start:end]-start)/length).clip(0,1)
            strength=o['shape']*min(1,length*speed/105)
            # Resume with a small reset. Ease down across a breath group,
            # then give connective endings a continuation cue.
            fade=(np.cos(np.pi*u)+1)*.5
            early=np.exp(-((u-.14)/.20)**2)
            link=np.exp(-((time[start:end]-end)*speed/11)**2)
            lift=.78 if c['ws'][j].endswith(('는데','지만','니까','어서','아서','면서','고','니','면','는데요')) else .24
            pit=(1.17*fade-.65)*(.70+.3*s)+.68*last*early+lift*s*link
            if not s:pit*=np.clip((end-time[start:end])*speed/23,0,1)
            dp[start:end]+=strength*pit/prev.ST
            dv[start:end]+=strength*(.065*fade-.032+.047*last*early-.086*s*link)
            if s:
                region=slice(end,indices[b])
                gap=(time[region]-end)
                w=np.minimum(gap,d[b-1]-gap)*speed
                gate=np.clip((w-.7)/2.7,0,1)*strength
                dv[region]-=gate*min(1.35,1.8*s)
                mask[region]+=gate*.68
                start=indices[b]
                last=s
    from v17.phrase import melody
    melody(c,spans,d,cuts,speed,o,dp,dv)
    return dp,dv,mask

def acoustic(w,c,speed,seed,o,trace=None):
    x,d,cuts,joins=shape(w,c,speed,seed,o)
    if trace is not None:
        trace.append(dict(words=c['ws'],role=c['kind'],mood=c['style'],prior=c['background'],request=c['request'],
                          focus=c['focus'].tolist(),durations=d.tolist(),spans=prev.word_spans(c['ids']),
                          pauses=cuts,joins=joins))
    dp,dv,mask=modify(c,d,cuts,joins,speed,o)
    idx,loc=p._regulate(d,0)
    idx=np.asarray(idx)
    offsets=np.r_[0,d.cumsum()]
    is_list=enumeration(c['ids'])
    if is_list:
        # Only taper isolated spoken letters. Keep all connected words intact.
        phase=(np.arange(len(idx))+.5-offsets[idx])/d[idx]
        vowel=(np.asarray(c['ids'])[idx]>=21)&(np.asarray(c['ids'])[idx]<=41)
        fade=np.clip(np.minimum((phase-.015)/.20,(.977-phase)/.29),0,1)
        o['isolated']=np.where(vowel,.5-.5*np.cos(np.pi*fade),0.)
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
        yield f,start+k==len(idx)
