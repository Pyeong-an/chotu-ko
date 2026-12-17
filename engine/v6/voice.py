"""Pitch-adaptive voiced-band balance. Fourfold OLA, no phase reset at push boundaries."""
import numpy as np

class Voice:
    # 50 ms window, half-frame centered, 12.5 ms hop
    def __init__(self,w,seed,soften=.7,clean=.7):
        self.mean=w['mean'][[0,1,50,51,52,53,54]]
        self.std=w['std'][[0,1,50,51,52,53,54]]
        self.pending=np.empty((0,7),'f')
        self.audio=np.zeros(450,'f')
        self.tail=np.zeros(900,'f')
        self.skip=450
        self.rng=np.random.default_rng(seed+988)
        self.window=(np.hanning(1201)[:-1]/np.sqrt(1.5)).astype('f')
        self.freq=np.arange(601,dtype='f')*20.
        self.soft=soften
        self.clean=clean
        self.mid=np.interp(self.freq,[0,250,700,960,1400,2080,3000,3800,4500],[0,.01,.025,.08,.13,.115,.04,.02,0]).astype('f')
        self.high=np.interp(self.freq,[0,2100,3400,4400,6800,9400,12000],[0,0,.08,.40,.37,.22,.08]).astype('f')
        self.gain=np.interp(self.freq,[0,380,700,1250,2250,3500,5100,9700,12000],[.96,.965,1.045,1.015,.986,1.,.933,.934,.92]).astype('f')

    def push(self,y,frames,final):
        z=frames[:,[0,1,50,51,52,53,54]]*self.std+self.mean
        self.pending=np.concatenate((self.pending,z))
        self.audio=np.concatenate((self.audio,y))
        if final:self.audio=np.pad(self.audio,(0,450))
        length=(len(self.audio)-900)//300
        if length<=0:return np.empty(0,'f')
        a=self.pending[:length]
        self.pending=self.pending[length:].copy()
        xs=np.lib.stride_tricks.sliding_window_view(self.audio,1200)[::300]
        self.audio=self.audio[length*300:].copy()
        spec=np.fft.rfft(xs*self.window)
        # Clean out-of-grid upper partials only in voiced frames. Preserve fricatives.
        hz=np.exp(a[:,:1].clip(4.7,6.15))
        v=((a[:,1:2]-.17)/.74).clip(0,1)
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
        diffuse=self.soft*v*strength*self.mid
        spec*=1+v*(self.gain-1)-.39*diffuse
        spec+=noise*np.sqrt((.5*diffuse*envelope).clip(0))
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
