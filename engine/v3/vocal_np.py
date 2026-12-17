"""NumPy CPU inference for v3.vocal.Vocal, with bounded streaming context.

Pass unprefixed float32 state_dict arrays. For small GEMMs, set BLAS threads
to one in the launcher before importing numpy. No global RNG or thread changes.
"""
import numpy as np


_DILATIONS = (1, 3, 9, 1, 3, 9, 1)
_HARMONICS = np.arange(1, 13, dtype=np.float32)
_CONTEXT = 4
_BLOCK_FRAMES = 24


def _up(x, rate, offset):
    """Linear interpolation with align_corners=False, using global time indices."""
    begin = offset * rate
    u = np.arange(begin, begin + len(x) * rate, dtype=np.float32)
    u = (u + .5) * np.float32(1 / rate) - .5 - offset
    np.clip(u, 0, len(x) - 1, out=u)
    left = u.astype(np.intp)
    a = (u - left.astype(np.float32))[:, None]
    return x[left] * (1 - a) + x[np.minimum(left + 1, len(x) - 1)] * a


def _silu(x):
    return x / (1 + np.exp(-x))


def _conv(x, layer, dilation=1):
    """Time-major zero-padded 1D cross-correlation, one float32 GEMM."""
    mat, bias, width = layer
    if width > 1:
        n, channels = x.shape
        cols = np.empty((n, width, channels), dtype=np.float32)
        for k in range(width):
            shift = (k - width // 2) * dilation
            if shift < 0:
                cols[:-shift, k] = 0
                cols[-shift:, k] = x[:shift]
            elif shift > 0:
                cols[-shift:, k] = 0
                cols[:-shift, k] = x[shift:]
            else:
                cols[:, k] = x
        x = cols.reshape(n, -1)
    y = x @ mat
    y += bias
    return y


def _block(x, layers, name, dilation=1):
    y = _conv(x, layers[name + '.a'], dilation)
    return x + _conv(_silu(y), layers[name + '.b'])


class Generator:
    """Single utterance. Every input frame yields 300 samples after flushing.

    Four frames of lookahead cover the low/middle filters and interpolation.
    At 4 kHz, top + residual stack + output have radius 1 + 27 + 2 = 30,
    so we need less than one additional 50-step frame on either side there.
    """
    def __init__(self, w, seed=31):
        self.layers = {}
        for key, tensor in w.items():
            if key.endswith('.weight'):
                name = key[:-7]
                weight = np.asarray(tensor, dtype=np.float32)
                out, _, width = weight.shape
                mat = np.ascontiguousarray(weight.transpose(2, 1, 0)).reshape(-1, out)
                self.layers[name] = mat, np.asarray(w[name + '.bias'], dtype=np.float32), width
        self.mean = np.asarray(w['mean'], dtype=np.float32)[[0, 1, 87]]
        self.std = np.asarray(w['std'], dtype=np.float32)[[0, 1, 87]]
        self.rng = np.random.default_rng(seed)
        self.phase = self.rng.random(dtype=np.float32)
        self.cycles = 0.
        self.offset = self.past = 0
        self.f = np.empty((0, 88), dtype=np.float32)
        self.noise = np.empty((0, 8), dtype=np.float32)
        self.done = False

    def push(self, f, final=False):
        """Accept (N,88) confirmed frames, return fresh 1-D mono float32 PCM."""
        if self.done:
            raise ValueError('stream already finished')
        f = np.asarray(f, dtype=np.float32)
        if f.ndim != 2 or f.shape[1] != 88 or (not len(f) and not final):
            raise ValueError('expected (N,88) confirmed frames')
        # Even for one very long push, bound the large 4 kHz activation arrays.
        if len(f) > _BLOCK_FRAMES:
            pieces = []
            for start in range(0, len(f), _BLOCK_FRAMES):
                end = start + _BLOCK_FRAMES
                pieces.append(self._emit(f[start:end], final and end >= len(f)))
            return np.concatenate(pieces)
        return self._emit(f, final)

    def _emit(self, f, final):
        self.done = bool(final)
        self.f = np.concatenate((self.f, f))
        noise = self.rng.standard_normal((50 * len(f), 8), dtype=np.float32)
        self.noise = np.concatenate((self.noise, noise))
        lo = self.past
        hi = len(self.f) if final else len(self.f) - _CONTEXT
        if hi <= lo:
            return np.empty(0, dtype=np.float32)

        # Collect conditioning at 80, 400 and 4000 Hz. Absolute indices keep
        # interpolation roundoff independent of the choice of chunk sizes.
        w = self.layers
        h = _block(_conv(self.f, w['pre']), w, 'low')
        h = _conv(_up(_silu(h), 5, self.offset), w['mid'])
        h = _block(h, w, 'middle')
        # Only one neighboring frame is needed by the high-rate network.
        start, end = max(0, lo - 1) * 50, min(len(self.f), hi + 1) * 50
        h = _up(_silu(h), 10, self.offset * 5)[start:end]
        h = _conv(h, w['top'])

        z = self.f[:, [0, 1, 87]] * self.std + self.mean
        z[:, 0] = np.exp(z[:, 0].clip(4.7, 6.15).astype(np.float64))
        z[:, 1] = z[:, 1].clip(0, 1)
        z[:, 2] = z[:, 2].clip(-7.5, -.7)
        z = _up(z, 50, self.offset)[start:end]
        cycles = np.cumsum(z[:, 0] / 4000, dtype=np.float64) + self.cycles
        left,right=lo*50-start,hi*50-start
        vol=np.exp(z[:,2:3])
        source=self.noise[start:end]*.6
        def decode(k,air):
            # Advance by k output samples, then align to the original 24 kHz clock.
            angle=((self.phase+cycles+z[:,0]*(k/24000.))%1).astype('f')[:,None]*_HARMONICS*(2*np.pi)
            drive=np.concatenate((np.sin(angle),np.cos(angle)),axis=1)*z[:,1:2]
            a=_conv(np.concatenate((h,drive,source*air),axis=1),w['input'])
            for i,dilation in enumerate(_DILATIONS):
                a=_block(a,w,f'blocks.{i}',dilation)
            pcm=(_conv(_silu(a),w['out'])*vol).reshape(-1)
            return np.roll(pcm,k)[left*6:right*6].reshape(-1,6)
        if not hasattr(self,"opt"):self.opt={}
        y=decode(0,1.)
        g=z[left:right,1:2]
        if g.max()>.25:
            dry=decode(0,0.)
            avg=(decode(-2,0.)+dry+decode(2,0.))/3
            strength=((g-.22)/.66).clip(0,1)
            y+=strength*(.94*(avg-dry)-self.opt.get('deair',.23)*(y-dry))
        # Next window begins its source one frame before the next output.
        # Never advance phase or draw noise twice for overlapping frames.
        prefix = (hi - 1) * 50 - start
        if prefix > 0:
            self.cycles = cycles[prefix - 1]
        drop = hi if final else max(0, hi - _CONTEXT)
        self.offset += drop
        self.past = hi - drop
        self.f = self.f[drop:].copy()
        self.noise = self.noise[50 * drop:].copy()
        return y.reshape(-1)
