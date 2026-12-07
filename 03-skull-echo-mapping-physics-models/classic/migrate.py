"""Refraction-aware plane-wave migration (delay-and-sum) of the deconvolved bb0 echoes.
Stage 1: image with water speed -> outer bone surface z_o(x) (+ scalp).
Stage 2: image BELOW the picked surface with bone speed, travel times by Fermat's principle
         through the picked surface (refraction) -> inner table = strongest deep NEGATIVE ridge.
All depths in mm below the array face; lateral x in mm (m.Y_MM)."""
import numpy as np
import torch
from core import *

dev = torch.device("cpu")
XE = m.Y_MM[m.ELEM_COLS]                         # element x (mm)
COLS = np.arange(m.ELEM_COLS[0] - 6, m.ELEM_COLS[-1] + 7)
XI = m.Y_MM[COLS]                                # image columns (mm), 0.3 mm spacing
DZ = 0.1
Z1 = np.arange(0.5, 40.0, DZ)                    # stage-1 depths
ZB = np.arange(0.0, 20.0, DZ)                    # stage-2 depths below the outer surface
C1, CBI = 1.5, 2.8                               # mm/us


def _sample(r, t_us):
    """r: (64, NT) torch; t_us: (64, ...) torch two-way times -> linear interpolation"""
    idx = t_us / (DT * 1e6)
    i0 = idx.floor().long().clamp(0, NT - 2); f = (idx - i0).clamp(0, 1)
    sh = t_us.shape; rr = r
    i0f = i0.reshape(sh[0], -1); ff = f.reshape(sh[0], -1)
    v = torch.gather(rr, 1, i0f) * (1 - ff) + torch.gather(rr, 1, i0f + 1) * ff
    v = torch.where((idx.reshape(sh[0], -1) < 0) | (idx.reshape(sh[0], -1) > NT - 2), torch.zeros_like(v), v)
    return v.reshape(sh)


def apod(dx, z, fnum=0.8):
    return (np.abs(dx) <= z / (2 * fnum) + 1.0).astype(np.float32)


def image1(r):
    rt = torch.tensor(r, dtype=torch.float32)
    Z, X = np.meshgrid(Z1, XI, indexing="ij")
    dx = X[None] - XE[:, None, None]
    trx = np.sqrt(dx ** 2 + Z[None] ** 2) / C1
    ttx = Z[None] / C1
    w = apod(dx, Z[None])
    v = _sample(rt, torch.tensor(trx + ttx, dtype=torch.float32)).numpy()
    return (v * w).sum(0) / (w.sum(0) + 1e-6)


def mute_outer(r, zo, mute_us):
    """zero each trace until mute_us after its earliest possible outer-surface echo"""
    r = r.copy(); t = np.arange(NT) * DT * 1e6
    for e in range(len(XE)):
        tmin = (zo / C1 + np.sqrt((XI - XE[e]) ** 2 + zo ** 2) / C1).min()
        r[e, t < tmin + mute_us] = 0
    return r


def image2(r, zo, cb=CBI, win=12.0, mute_us=0.0):
    """bone image below surface zo(XI); returns (len(ZB), len(XI))"""
    if mute_us > 0: r = mute_outer(r, zo, mute_us)
    rt = torch.tensor(r, dtype=torch.float32)
    S = torch.tensor(np.stack([XI, zo], 1), dtype=torch.float32)                 # (K,2)
    Px = torch.tensor(XI, dtype=torch.float32)[None, :].expand(len(ZB), -1)       # (NZ, NX)
    Pz = torch.tensor(zo, dtype=torch.float32)[None, :] + torch.tensor(ZB, dtype=torch.float32)[:, None]
    # bone leg |S - P| for all S: (NZ, NX, K)
    dxs = Px[..., None] - S[:, 0]
    dzs = Pz[..., None] - S[:, 1]
    far = (dxs.abs() > win)
    leg = torch.sqrt(dxs ** 2 + dzs ** 2) / cb
    leg = torch.where(far | (dzs < 0), torch.full_like(leg, 1e3), leg)
    ttx = (S[:, 1] / C1)[None, None, :] + leg
    ttx = ttx.min(-1).values                                                     # (NZ, NX)
    out = torch.zeros(len(ZB), len(XI)); wsum = torch.zeros(len(ZB), len(XI))
    for e in range(len(XE)):
        we = torch.tensor(np.abs(XI - XE[e]) <= (zo + ZB[:, None]) / 1.6 + 1.0, dtype=torch.float32)
        if we.sum() == 0: continue
        a = torch.sqrt((S[:, 0] - XE[e]) ** 2 + S[:, 1] ** 2) / C1                # (K,)
        trx = (a[None, None, :] + leg).min(-1).values
        v = _sample(rt[e:e + 1], (trx + ttx)[None])[0]
        out += v * we; wsum += we
    return (out / (wsum + 1e-6)).numpy()


def dp(score, maxjump, pen):
    return dp_track(score, maxjump, pen)


Q = dict(eps=0.03, first_frac=0.45, out_pen=0.05, gain_db_mm=0.5, in_pen=0.03, in_maxjump=3, zb_min=1.5, lat_avg=5, mode="dp",
         scalp_rel=0.08, smooth=5, smooth_in=15)


def stage_a(e, q=Q):
    r = deconv(e, q["eps"])
    I1 = image1(r)
    pos = np.clip(I1, 0, None).T                    # (NX, NZ)
    pos = pos / (np.percentile(pos.max(1), 90) + 1e-30)
    jo = dp(np.minimum(pos, 1.0), maxjump=4, pen=q["out_pen"])
    zo = Z1[0] + np.array([refine(I1[:, k], jo[k], 1) for k in range(len(XI))]) * DZ
    zo = ndimage.median_filter(zo, q["smooth"], mode="nearest")
    zs = np.full(len(XI), np.nan)
    for k in range(len(XI)):
        hi = jo[k] - int(1.0 / DZ); lo = int(1.0 / DZ)
        if hi > lo + 2:
            j = lo + np.argmax(pos[k, lo:hi])
            if pos[k, j] > q["scalp_rel"]: zs[k] = Z1[j]
    I2 = image2(r, zo)
    amp = np.array([max(I1[jo[k], k], 1e-9) for k in range(len(XI))])
    return dict(I1=I1.astype(np.float32), I2=I2.astype(np.float32), zo=zo, zs=zs, amp=amp)


def scalp_pick(I1, zo, thr=0.07):
    """skin surface = EARLIEST positive echo above thr (x the typical bone echo) at least 1 mm above the bone"""
    pos = np.clip(I1, 0, None).T; pos = pos / (np.percentile(pos.max(1), 90) + 1e-30)
    zs = np.full(len(XI), np.nan)
    for k in range(len(XI)):
        jo = int(round((zo[k] - Z1[0]) / DZ)); hi = jo - int(1.0 / DZ); lo = int(1.0 / DZ)
        if hi <= lo + 2: continue
        seg = pos[k, lo:hi]; idx = np.nonzero(seg > thr)[0]
        if len(idx):
            j = idx[0]
            while j + 1 < len(seg) and seg[j + 1] >= seg[j]: j += 1
            zs[k] = Z1[lo + j]
    return zs


def stage_b(A, q=Q):
    I2, zo, amp = A["I2"], A["zo"], A["amp"]
    zs = scalp_pick(A["I1"], zo, q.get("scalp_thr", 0.07))
    neg = np.clip(-I2, 0, None) / amp[None, :]
    neg = ndimage.uniform_filter1d(neg, q.get("lat_avg", 1), axis=1)
    neg = neg * 10 ** (q["gain_db_mm"] * ZB / 20)[:, None]
    neg[ZB < q["zb_min"]] = 0
    if q.get("mode", "dp") == "dp":
        ji = dp(neg.T, maxjump=q["in_maxjump"], pen=q["in_pen"])
    else:      # deepest negative peak above `level` x column max
        ji = np.zeros(len(XI), int)
        for k in range(len(XI)):
            c = neg[:, k] / (neg[:, k].max() + 1e-30); idx = np.nonzero(c > q["level"])[0]
            j = idx.max() if len(idx) else np.argmax(c)
            while j + 1 < len(c) and c[j + 1] >= c[j]: j += 1
            while j - 1 >= 0 and c[j - 1] > c[j]: j -= 1
            ji[k] = j
    zb = ZB[0] + np.array([refine(I2[:, k], ji[k], -1) for k in range(len(XI))]) * DZ
    if q.get("conf", 0) > 0:     # low-confidence picks (weak echo) -> interpolate from confident neighbours
        sc = neg[ji, np.arange(len(XI))]
        ok = sc > q["conf"] * np.percentile(sc, 90)
        if ok.sum() >= 3:
            zb = np.interp(np.arange(len(XI)), np.nonzero(ok)[0], zb[ok])
    zb = ndimage.median_filter(zb, q.get("smooth_in", q["smooth"]), mode="nearest")
    ce = np.searchsorted(COLS, m.ELEM_COLS)
    zo_e, zb_e = zo[ce], zb[ce]
    zs_e = ndimage.median_filter(np.where(np.isnan(zs), zo, zs), 5, mode="nearest")[ce]
    zs_e = np.minimum(zs_e, zo_e)
    d0 = zs_e                                        # water gap (1500-equivalent)
    d1 = (zo_e - zs_e) * CS / CW                     # soft tissue: time measured at 1500 -> thickness at 1610
    d2 = zb_e                                        # bone-speed (2800) image depth = travel-time-equivalent thickness
    return np.column_stack([d0, d1, d2]), zb


def estimate_mig(e, q=Q, return_all=False):
    A = stage_a(e, q); est, zb = stage_b(A, q)
    if return_all:
        A["zb"] = zb; return est, A
    return est
