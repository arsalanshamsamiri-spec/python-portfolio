"""Classic (non-learned) skull travel-time estimator from the broadband bb0 ping.
1. Wiener-deconvolve each element's echo with the calibrated flat-bone echo -> reflectivity trace r(t)
2. Outer bone surface: DP-tracked strong POSITIVE ridge across elements (smooth in time)
3. Scalp surface: first weak positive echo before the bone echo (gives d0, d1)
4. Inner table: DP-tracked NEGATIVE ridge at delay tau after the outer echo (tau = bone two-way time)
5. d2_equiv = 2800 * tau / 2 -> layered model -> 500 kHz Helmholtz phases (no k-Wave sim)."""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.signal import hilbert
CH = Path(__file__).resolve().parent
sys.path.insert(0, str(CH)); sys.path.insert(0, str(CH.parent))
from common import *
import helm

CW, CS, CB = 1500.0, 1610.0, 2800.0
NT = NT_E


def _cal():
    d = np.load(CH / "cal_bb0.npz")
    out = {}
    for k in d:
        D = float(k[1:]); e = d[k][32].astype(float)          # centre element
        t0 = 2 * D * 1e-3 / CW                                 # true two-way time of the reflector
        i0 = int(round(t0 / DT))
        w = np.zeros(NT); seg = e[i0 - 150:i0 + 150]           # +-4.8 us window around it
        win = np.hanning(len(seg)); w[:150] = (seg * win)[150:]; w[-150:] = (seg * win)[:150]   # circular, zero lag at t0
        out[D] = w / 0.553                                     # per unit reflection coefficient
    return out


CAL = None


def deconv(e, eps=0.03, D=5.0):
    """Wiener deconvolution -> band-limited reflectivity (spike at the two-way time of each interface)."""
    global CAL
    if CAL is None: CAL = _cal()
    W = np.fft.rfft(CAL[D])
    E = np.fft.rfft(e.astype(float), axis=1)
    # keep it band-limited: gaussian taper in frequency to 2 MHz
    fr = np.fft.rfftfreq(NT, DT)
    taper = np.exp(-(fr / 1.6e6) ** 4)
    R = E * np.conj(W) / (np.abs(W) ** 2 + eps * np.abs(W).max() ** 2) * taper
    return np.fft.irfft(R, NT, axis=1)


def dp_track(score, maxjump, pen):
    """maximise sum score[i, t_i] - pen * |t_i - t_{i-1}| with |jump| <= maxjump (samples). score: n x T."""
    n, T = score.shape
    acc = score[0].copy(); back = np.zeros((n, T), int)
    offs = np.arange(-maxjump, maxjump + 1)
    for i in range(1, n):
        best = np.full(T, -np.inf); arg = np.zeros(T, int)
        for o in offs:
            src = np.roll(acc, o) - pen * abs(o)
            if o > 0: src[:o] = -np.inf
            elif o < 0: src[o:] = -np.inf
            upd = src > best; best[upd] = src[upd]; arg[upd] = (np.arange(T) - o)[upd]
        acc = best + score[i]; back[i] = arg
    path = np.zeros(n, int); path[-1] = int(np.argmax(acc))
    for i in range(n - 1, 0, -1): path[i - 1] = back[i, path[i]]
    return path


def refine(tr, j, sign):
    """sub-sample peak by parabolic interpolation of sign*tr around j"""
    y = sign * tr
    j = int(np.clip(j, 1, len(y) - 2))
    a, b, c = y[j - 1], y[j], y[j + 1]
    den = a - 2 * b + c
    return j + (0.5 * (a - c) / den if den < 0 else 0.0)


P = dict(eps=0.03, t_min_us=3.0, out_rel=0.35, out_pen=0.02, in_pen=0.05, tau_min_us=1.2, tau_max_us=12.0,
         in_maxjump=6, depth_w=0.0, first_frac=0.5, scalp_rel=0.06, soft_default=4.0)


def estimate(e, p=P, return_all=False):
    r = deconv(e, p["eps"])
    n = r.shape[0]
    env = np.abs(hilbert(r, axis=1))
    t_us = np.arange(NT) * DT * 1e6
    # ---- outer bone surface: earliest strong positive ridge.  score = positive part, gated, with a preference for EARLY
    pos = np.clip(r, 0, None)
    pos[:, t_us < p["t_min_us"]] = 0
    mx = pos.max(1, keepdims=True) + 1e-30
    s_out = pos / mx
    # earliest echo reaching first_frac of the trace maximum is the bone (scalp echo is ~6x weaker)
    first = np.array([np.argmax(s_out[i] > p["first_frac"]) for i in range(n)])
    gate = np.abs(np.arange(NT)[None, :] - first[:, None]) < int(1.5e-6 / DT)
    sc = np.where(gate, s_out, 0) - p["out_pen"] * 0
    jo = dp_track(sc, maxjump=int(1.2e-6 / DT), pen=p["out_pen"])
    to = np.array([refine(r[i], jo[i], 1) for i in range(n)]) * DT
    # ---- scalp: strongest positive echo between 1 us after the start and 1.2 us before the bone echo
    ts = np.zeros(n)
    for i in range(n):
        lo, hi = int(p["t_min_us"] * 1e-6 / DT), int(to[i] / DT - 1.2e-6 / DT)
        if hi > lo + 3 and pos[i, lo:hi].max() > p["scalp_rel"] * pos[i, jo[i]]:
            ts[i] = (lo + np.argmax(pos[i, lo:hi])) * DT
        else:
            ts[i] = np.nan
    # ---- inner table: negative ridge at lag tau after outer echo, tracked jointly
    lags = np.arange(int(p["tau_min_us"] * 1e-6 / DT), int(p["tau_max_us"] * 1e-6 / DT))
    neg = np.zeros((n, len(lags)))
    for i in range(n):
        idx = jo[i] + lags; ok = idx < NT
        v = np.zeros(len(lags)); v[ok] = -r[i, idx[ok]]
        neg[i] = np.clip(v, 0, None) / (pos[i, jo[i]] + 1e-30)
    # weight later echoes up (attenuation in bone), optional
    neg = neg * np.exp(p["depth_w"] * lags * DT * 1e6)[None, :]
    ji = dp_track(neg, maxjump=p["in_maxjump"], pen=p["in_pen"])
    ti = np.array([refine(r[i], jo[i] + lags[ji[i]], -1) for i in range(n)]) * DT
    tau = ti - to
    # ---- convert to layers
    ts_f = np.where(np.isnan(ts), np.nan, ts)
    d0 = ts_f * CW / 2 * 1e3
    d1 = (to - ts_f) * CS / 2 * 1e3
    bad = np.isnan(d0)
    tot = to * CW / 2 * 1e3      # fallback: all water
    d0 = np.where(bad, tot, d0); d1 = np.where(bad, 0.0, d1)
    d0 = ndimage.median_filter(d0, 5, mode="nearest"); d1 = ndimage.median_filter(d1, 5, mode="nearest")
    d2 = tau * CB / 2 * 1e3
    est = np.column_stack([d0, d1, d2])
    if return_all:
        return est, dict(r=r, to=to, ti=ti, ts=ts)
    return est


# ------------------------------------------------------------------ phases without k-Wave
def layered_grid(est):
    full = np.stack([np.interp(np.arange(NY), m.ELEM_COLS, est[:, k]) for k in range(3)], 1)
    c, r, a, lab = m.layered_medium(full[:, 0], full[:, 1], full[:, 2])
    return c, r, a


def helm_phases(est):
    return helm.phases(*layered_grid(est))[0]


def coh(a, b):
    return float(abs(np.exp(1j * (np.asarray(a) - np.asarray(b))).mean()))
