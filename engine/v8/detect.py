"""Estimate narrow image components, with independent harmonic and onset guards."""
import io
from voice_assets import asset
import numpy as np

with np.load(io.BytesIO(asset('detector.npz')),allow_pickle=False) as z:
    layers=[(np.ascontiguousarray(z[k+'.weight'].T,dtype='f'),z[k+'.bias'].astype('f')) for k in ('0','2','4')]

def estimate(raw,hz,voice):
    L=np.log(abs(raw)+.0001)
    k=np.arange(48,531)
    f=k.astype('f')*20
    z=L[:,k]
    def dist(c):
        return np.abs(((f-c)/hz+.5)%1-.5)
    d0,d4,d8=dist(0),dist(4000),dist(8000)
    x=np.empty((*z.shape,18),'f')
    x[:,:,0]=d0*4-1
    x[:,:,1]=d4*4-1
    x[:,:,2]=d8*4-1
    x[:,:,3]=f/4800-1
    x[:,:,4]=(hz-260)/90
    x[:,:,5]=(voice.clip(0,1)-.75)*4
    x[:,:,6]=(z-L.max(axis=1,keepdims=True)+4)/2
    x[:,:,7]=(z+1)*.48
    for i,n in enumerate((1,2,4,7,11)):
        left=L[:,k-n];right=L[:,k+n]
        x[:,:,8+2*i]=z-(left+right)*.5
        x[:,:,9+2*i]=abs(left-right)*.5
    h=x.reshape(-1,18).clip(-4,4)
    for w,b in layers[:2]:
        h=h@w+b
        h/=1+np.exp(-h)
    pred=1/(1+np.exp(-(h@layers[2][0]+layers[2][1])))
    return pred.reshape(z.shape),d0,np.minimum(d4,d8),f

def correction(raw,hz,voice,amp=1.,width=38.,floor=.17,blend=.45):
    # Voice is the unscaled voiced confidence from the original 88 channels.
    power=(raw.real**2+raw.imag**2).sum(1)
    v=((voice[:,0]-.36)/.53).clip(0,1)
    strength=v*((np.sqrt(power/180000.)-.009)/.024).clip(0,1)
    i=np.flatnonzero(strength>.001)
    out=np.zeros(raw.shape,'f')
    if not len(i):return out
    p,d0,d,f=estimate(raw[i],hz[i],voice[i])
    tight=np.exp(-.5*(d*hz[i]/width)**2)
    body=np.interp(f,[950,1350,1700,2300,3600,5100,8100,9800,10600],[0,.16,.52,.92,1,1,.89,.53,.01]).astype('f')
    protect=((d0-.12)/.24).clip(0,1)
    protect=protect*protect*(3-2*protect)
    learned=((p-floor)/(.72-floor)).clip(0,1)
    val=(blend*learned+(1-blend))*tight
    out[i,48:531]=(val*body*protect*strength[i,None]*amp).clip(0,.95)
    return out
