"""Local Korean speech synthesis, NumPy only. Keep a bounded acoustic buffer."""
import io,zipfile
import numpy as np
import portable as p
from v3.vocal_np import Generator

def unpack(buf):
    with np.load(buf,allow_pickle=False) as w:
        return {k:w[k].astype('f')*(w[k+'#'] if k+'#' in w else 1.)
                for k in w.files if not k.endswith('#')}

def load_weights(path='chotu-ko-v3.pyz'):
    with zipfile.ZipFile(path) as z:
        def get(key):
            name='weights/'+key+'.npz'
            return unpack(io.BytesIO(z.read(name))) if name in z.namelist() else None
        return get('pred'),get('wave'),get('ref')

def residual(w,x,noise):
    h=p._linear(w,'proj',np.concatenate((x,noise),axis=1))
    for i,dil in enumerate((1,2,1)):
        key=f'blocks.{i}'
        a=np.pad(p._norm(w,key+'.norm',h),((dil,dil),(0,0)))
        c=sum(a[j*dil:j*dil+len(x)]@w[key+'.conv.weight'][:,:,j].T for j in range(3))
        h+=.7*p._linear(w,key+'.lin',p._silu(c+w[key+'.conv.bias']))
    return p._linear(w,'head',h)*w['amount']

def improve(raw,ref,seed,mix=.0,noise=.8,smooth=.58,top=1.23,**opt):
    rng=np.random.default_rng(seed)
    x=np.empty((0,88),'f')
    r=np.empty((0,16),'f')
    lo=0
    for piece,final in raw:
        x=np.concatenate((x,piece))
        r=np.concatenate((r,rng.standard_normal((len(piece),16),dtype='f')*noise))
        hi=len(x) if final else len(x)-5
        if hi<=lo:continue
        f=x.copy()
        f[:,2:50]*=opt.get('contrast',1.055)
        f[:,87]*=opt.get('level',1.02)
        if mix and ref is not None:f+=mix*residual(ref,x,r)
        v=(f[:,1]*.4648262+.6841551).clip(0,1)
        pitch=np.pad(f[:,0],(2,2),mode='edge')
        mask=np.pad(v,(2,2),mode='edge')
        ws=[a*(mask[i:i+len(x)]+.10) for i,a in enumerate([.065,.235,.4,.235,.065])]
        avg=sum(w*pitch[i:i+len(x)] for i,w in enumerate(ws))/sum(ws)
        z=(f[:,0]*(1-smooth)+avg*smooth)*opt.get('spread',1.)
        z-=.65*np.maximum(0,z-top)
        f[:,0]=z+np.log(opt.get('pitch',.97))/.24702926
        f[:,1]=(f[:,1]+.396)*opt.get('dynamics',1.)-.396
        yield f[lo:hi],final
        start=max(0,hi-5)
        x=x[start:].copy()
        r=r[start:].copy()
        lo=hi-start



