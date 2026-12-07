"""
R3 (reach_cost): sanity check of the ray model against full-wave 2D k-Wave (C++ binary, 1 thread).
Same geometry as ablate/A03_reachable_zone.py: a coronal slice of ernie, the helmet arc (R 120 mm, 75 deg,
EEG gaps) re-centred on each target with its axis pointing outward. k-Wave: time-reversal phases, then the
focused beam; T2D = p(target)/p(water). Ray model on the same slice with k-Wave's own tissue values.
Run: OMP_NUM_THREADS=1 python R3_kwave2d_check.py
"""
import sys, time, glob, os
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, "/home/user/work/sonic-eeg-code/ablate")
import ablate_common as A
from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder

OUT = Path(__file__).resolve().parent
TMP = OUT / "kw_tmp"; TMP.mkdir(exist_ok=True)
DXMM = 0.6
lab, aff = A.load_ernie("/home/user/work/sonic-eeg-code/m2m_ernie")
bc, hc = A.head_geometry(lab)
PROPS = dict(A.day6().PROPS); PROPS[20] = PROPS[2]
e1, e2 = A.plane_basis(np.array([0, 0, 1.0]), "coronal")
nvec = np.cross(e1, e2)

N = int(round(2 * (A.SHELL_R_MM + 8) / DXMM)); N += N % 2
DX = DXMM * 1e-3
kg = kWaveGrid([N, N], [DX, DX])
dt = 0.3 * DX / 2800.0
Nt = int(np.ceil(1.5 * N * DX / 1500.0 / dt)); kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
ramp = np.clip(t / (3 / A.F0), 0, 1)
C = (N // 2, N // 2)
print(f"grid {N}x{N} at {DXMM} mm, {Nt} steps")


def run(g, src_mask, sig, sensor_mask, rec, water=False):
    s = kSource(); s.p_mask = src_mask; s.p = sig
    out = kspaceFirstOrder(kg, A.kw_medium(g, water=water), s, kSensor(mask=sensor_mask, record=rec), pml_size=20,
                           quiet=True, backend="cpp", num_threads=1, data_path=str(TMP))
    for f in glob.glob(str(TMP / "*.h5")):
        os.remove(f)
    return out


def beam(g, mask, phases, water=False):
    sig = ramp[None, :] * np.sin(2 * np.pi * A.F0 * t[None, :] + phases[:, None])
    sm_ = np.zeros((N, N), bool); sm_[C] = True                        # cpp backend records p only: one point
    o = np.asarray(run(g, mask, sig, sm_, ["p"], water)["p"]).ravel()
    return np.abs(o).max()


def tr_phases(g, mask):
    m = np.zeros((N, N), bool); m[C] = True
    rec = np.asarray(run(g, m, (ramp * np.sin(2 * np.pi * A.F0 * t))[None, :], mask, ["p"])["p"])
    if rec.shape[0] != mask.sum():
        rec = rec.T
    win = t > t[-1] - 20 / A.F0
    return -np.angle((rec[:, win] * np.exp(-1j * 2 * np.pi * A.F0 * t[win])[None, :]).sum(1))


def ray2d(g, mask):
    """Ray model on the 2D slice, k-Wave tissue values. Equal weights (all arc points 120 mm from the focus)."""
    inner = ndimage.binary_fill_holes(np.isin(g, (1, 2, 3, 9, 4, 7, 8, 20)))
    sm = ndimage.gaussian_filter(inner.astype(float), 2.0 / DXMM)
    gr = np.gradient(sm)
    pts = np.argwhere(mask)
    Ts = []
    for p in pts:
        v = np.array(C, float) - p; L = np.linalg.norm(v); u = v / L
        s = np.arange(0, L, 0.5)
        q = np.rint(p[None] + u[None] * (s[:, None])).astype(int)          # s in grid units here
        q = np.clip(q, 0, N - 1)
        lb = g[q[:, 0], q[:, 1]]
        isb = np.isin(lb, (4, 7, 8))
        if not isb.any():
            Ts.append(1.0); continue
        # air inside head blocks
        hh = np.nonzero(lb > 0)[0]
        if ((lb[hh[0]:] == 0).any()):
            Ts.append(0.0); continue
        ib = np.argmax(isb); ob = len(isb) - 1 - np.argmax(isb[::-1])
        nrm = -np.array([gr[0][tuple(q[ib])], gr[1][tuple(q[ib])]]); nrm /= np.linalg.norm(nrm) + 1e-12
        cosi = abs(nrm @ u)
        c0, r0, _ = PROPS[int(lb[ib - 1])] if ib > 0 else PROPS[0]
        cb, rb, _ = PROPS[int(lb[ib])]
        c2, r2, _ = PROPS[int(lb[min(ob + 1, len(lb) - 1)])]
        s1 = np.sqrt(1 - cosi ** 2); sb = s1 * cb / c0
        if sb >= 1:
            Ts.append(0.0); continue
        cosb = np.sqrt(1 - sb ** 2); s2 = sb * c2 / cb; cos2 = np.sqrt(max(1 - s2 ** 2, 0))
        T1 = 2 * rb * cb * cosi / (rb * cb * cosi + r0 * c0 * cosb)
        T2 = 2 * r2 * c2 * cosb / (r2 * c2 * cosb + rb * cb * cos2)
        db = 0.0
        for k_ in np.unique(lb):
            if k_ > 0:
                db += (lb == k_).sum() * 0.5 * DXMM / 10 * PROPS[int(k_)][2] * (A.F0 / 1e6) ** 1.5
        Ts.append(T1 * T2 * 10 ** (-db / 20))
    return float(np.mean(Ts))


tc = A.tumor_center(lab)
cands = {"brain centre": bc, "tumour (A02 site)": tc, "lateral 40 mm": bc + 40 * e2, "superior 45 mm": bc + 45 * e1,
         "deep lateral 25 mm": bc - 25 * e2 + 10 * e1}
g0 = np.zeros((N, N), np.int16)
arc0, _ = A.arc_mask(g0, DXMM)
t0 = time.time()
pw = beam(g0, arc0, np.zeros(arc0.sum()), water=True); p_water = pw
print(f"water run {time.time()-t0:.0f} s, p_water {p_water:.3g}", flush=True)
rows = []
for name, p in cands.items():
    p = p - ((p - bc) @ nvec) * nvec                              # keep in the coronal plane through bc
    ax_t = A.nrm(p - hc); ax_t = A.nrm(ax_t - (ax_t @ nvec) * nvec)
    f1 = ax_t; f2 = np.cross(nvec, f1)
    g, off = A.cut_plane(lab, p, -f1, f2, N, DXMM)
    mask, in_head = A.arc_mask(g, DXMM)
    if in_head:
        print(name, "helmet hits head"); continue
    t1 = time.time()
    ph = tr_phases(g, mask); pf = beam(g, mask, ph)
    Tk = pf / p_water
    Tr = ray2d(g, mask)
    rows.append(dict(target=name, x=round(p[0], 1), y=round(p[1], 1), z=round(p[2], 1), label=int(lab[tuple(np.rint(p).astype(int))]),
                     T2D_kwave=round(float(Tk), 4), T2D_ray=round(Tr, 4), ratio_ray_over_kwave=round(Tr / Tk, 3)))
    print(rows[-1], f"{time.time()-t1:.0f} s", flush=True)
    A.write_csv(OUT / "kwave2d_vs_ray.csv", rows)
