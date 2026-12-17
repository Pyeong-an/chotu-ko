"""V6+ keeps the v6 front end, prosody, neural weights, texture, timing and PCM generator."""
from v6.release import prev,connect,settings,enumeration,acoustic
from v6.voice import Voice as Baseline
from .detect import correction
import numpy as np


class Voice(Baseline):
    # Like v6, use one OLA. Reduce the dry bins before adding the original
    # texture. The texture's spectrum and RNG are calculated on unmodified v6.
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
        diffuse=self.soft*v*strength*self.mid
        spec*=1+v*(self.gain-1)-.39*diffuse
        spec*=1-filt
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


