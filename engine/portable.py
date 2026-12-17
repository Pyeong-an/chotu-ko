"""NumPy-only 24 kHz single-speaker streaming inference for this experiment's NPZ."""
import argparse
import math
import os
import wave


import numpy as np
from frontend import encode

SR, HOP, N, TAIL = 24000, 300, 512, 212






def _linear(w, name, x):
    return x @ w[name+".weight"].T + w[name+".bias"]


def _norm(w, name, x):
    h = x - x.mean(-1, keepdims=True)
    h /= np.sqrt((h*h).mean(-1, keepdims=True)+1e-5)
    return h*w[name+".weight"] + w[name+".bias"]


def _depthwise(w, name, x, dil=1):
    # Time-major input with both history and lookahead already present.
    kernel = w[name+".weight"][:, 0].T
    size = len(x)-(len(kernel)-1)*dil
    y = np.broadcast_to(w[name+".bias"], (size, x.shape[1])).copy()
    for i, weight in enumerate(kernel):
        y += x[i*dil:i*dil+size]*weight
    return y


def _gelu(x):
    # Vector approximation of erf(x/sqrt(2)) from A&S 7.1.26.
    t = 1/(1+.2316418978*np.abs(x))
    p = ((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t
    c = .5*p*np.exp(-.5*x*x)
    return x*np.where(x < 0, c, 1-c)


def _ff(w, name, x):
    return _linear(w, name+".3", _gelu(_linear(w, name+".1", _norm(w, name+".0", x))))


def _silu(x):
    return x/(1+np.exp(-x))


def _attention(w, prefix, x, cache, offset, commit, look, window):
    n, d = x.shape
    pos = np.arange(n)+offset
    start = max(0, offset-window+1)
    keys = np.r_[0:min(2, start), start:offset+n]
    delta = keys[None, :] - pos[:, None]
    exclude = (delta > look) | ((delta < 1-window) & (keys[None, :] >= 2))
    keep = (keys < offset+commit) & ((keys < 2) | (keys >= offset+commit+1-window))
    width = 4-look
    new = []
    for j in range(4):
        h = _norm(w, prefix+".ln", x+w[prefix+".bias"][j])
        q, k, v = _linear(w, prefix+".qkv", h).reshape(n, 3, 4, d//4).transpose(1, 2, 0, 3)
        if cache:
            kc, vc, hc = cache[j]
            k = np.concatenate((kc, k), axis=1)
            v = np.concatenate((vc, v), axis=1)
        else:
            hc = np.zeros((width, d), "f")
        hx = np.concatenate((hc, h, np.zeros((look, d), "f")))
        local = _depthwise(w, prefix+".local", hx)
        logits = (q @ k.swapaxes(1, 2))*(1/math.sqrt(d//4))
        logits[:, exclude] = -np.inf
        att = np.exp(logits-logits.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        y = (att @ v).transpose(1, 0, 2).reshape(n, d)
        x = x + .65*_linear(w, prefix+".proj", y+local)
        a, g = np.split(_linear(w, prefix+".up", _norm(w, prefix+".norm", x)), 2, axis=-1)
        x += .65*_linear(w, prefix+".down", a*_silu(g))
        new.append((k[:, keep], v[:, keep], hx[commit:commit+width].copy()))
    return x, new


def _regulate(dur, offset):
    idx = np.repeat(np.arange(len(dur)), dur)
    t = np.arange(len(idx))
    d = dur[idx].astype("f")
    i = (t-(dur.cumsum()-dur)[idx]).astype("f")
    ratio = np.where(d > 1, i/np.maximum(d-1, 1), .5)
    loc = np.stack((ratio, ratio*ratio, np.minimum(i, 10)/10, np.minimum(d-1-i, 10)/10,
                    np.log(d), np.tanh((t+offset).astype("f")/300)), axis=1)
    return idx, loc














