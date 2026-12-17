"""Compressed word-contour Korean TTS. NumPy inference, bounded decoder and source state."""
import numpy as np
import portable as p
from v3 import phrasing
from v3.release import load_weights as read_weights,improve
from v3.vocal_np import Generator
from v4.korean import sentences



def linked(ids,i):
    # Keep a modifier and its dependent noun, or a light auxiliary, together.
    before=tuple(phrasing.VOCAB[t] for t in ids[max(0,i-3):i])
    after=tuple(phrasing.VOCAB[t] for t in ids[i+1:i+4])
    return (before in (('Lㅁ','Vㅏ','Tㄴ'),('Lㄷ','Vㅡ','Tㄴ'),('Lㄴ','Vㅡ','Tㄴ'))
            or before[-1:] in (('Tㄹ',),('Tㄴ',)) and after[:2] in
                 (('Lㅅ','Vㅜ'),('Lㄱ','Vㅓ'),('Lㄸ','Vㅐ'),('Lㅈ','Vㅣ'))
            or after[:2] in (('Lㅎ','Vㅐ'),('Lㅈ','Vㅝ'),('Lㅈ','Vㅜ')))

def word_spans(ids):
    stops=[j+1 for j,t in enumerate(ids) if j and (t<=2 or t>=49)]
    if not stops or stops[-1]!=len(ids):stops.append(len(ids))
    return list(zip([0]+stops[:-1],stops))

def encode(w,ids):
    # At most eight future phones affect a fully committed encoder row.
    cache=None
    for i in range(0,len(ids),12):
        win=ids[i:i+20]
        k=min(12,len(win))
        a=(np.arange(len(win),dtype='f')[:,None]+i)/np.array([1,2,4,8],'f')
        pos=np.concatenate((np.sin(a),np.cos(a)),axis=1)
        x=w['pred.embed.weight'][win]+.35*pos@w['pred.pos.weight'].T
        x,cache=p._attention(w,'pred.enc',x,cache,i,k,2,60)
        yield p._norm(w,'pred.encnorm',x[:k])



class Brightness:
    """Small causal FIR with smoothed high shelf. Retain history between blocks."""
    def __init__(self,gain):
        self.gain=gain
        self.delay=np.zeros(14,'f')
        n=np.arange(-7,8)
        h=np.sinc(.237*n)*np.hamming(15)
        self.low=(h/h.sum()).astype('f')
    def __call__(self,y):
        z=np.concatenate([self.delay,y])
        low=np.convolve(z,self.low,mode='valid')
        self.delay=z[-14:].copy()
        mid=z[7:-7]
        return mid+self.gain*(mid-low)


