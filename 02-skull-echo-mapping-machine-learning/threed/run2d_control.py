"""2D control for the 3D test: the same methods and the SAME error definition (zero-mean smooth random
bone-thickness error, Gaussian sigma 4.5 mm, RMS 0.5 / 1.0 mm) on the 2D TEST slice that is the central plane
of each 3D box.  Run: ../run.sh threed/run2d_control.py 140 0 [155 0 ...]   -> threed/cache2d/*.json"""
import sys, json
from pathlib import Path
import numpy as np
from scipy import ndimage
TD = Path(__file__).resolve().parent
sys.path.insert(0, str(TD.parent))
from common import *

OUT = TD / "cache2d"; OUT.mkdir(exist_ok=True)


def error_field(rms, seed, n=64, sigma=6.0):     # 6 elements x 0.75 mm = 4.5 mm, as in 3D (3 x 1.5 mm)
    rng = np.random.default_rng(seed)
    e = ndimage.gaussian_filter1d(rng.standard_normal(n), sigma, mode="reflect")
    e -= e.mean(); return e * rms / np.sqrt((e ** 2).mean())


def tr_A(c, rho, a):
    mm = np.zeros((NX, NY), bool); mm[m.TARGET] = True
    rec = m.run(c, rho, a, mm, (m.RAMP * np.sin(2 * np.pi * m.F0 * m.T_F))[None, :], m.ARRAY_MASK, m.NT_F, m.DT)
    if rec.shape[0] != m.N_ELEMENTS: rec = rec.T
    win = m.T_F > m.T_F[-1] - 20 / m.F0
    return (rec[:, win] * np.exp(-1j * 2 * np.pi * m.F0 * m.T_F[win])[None, :]).sum(1)


def cachedA(name, fn):
    f = OUT / f"A_{name}.npy"
    if not f.exists(): np.save(f, fn())
    return np.load(f)


def layered_A(est64):
    full = np.stack([np.interp(np.arange(NY), m.ELEM_COLS, est64[:, k]) for k in range(3)], 1)
    ce, re, ae, _ = m.layered_medium(full[:, 0], full[:, 1], full[:, 2])
    return tr_A(ce, re, ae)


a = sys.argv[1:]
w = m.ASSUMED["water"]
Aw = cachedA("water", lambda: tr_A(np.full((NX, NY), w[0]), np.full((NX, NY), w[1]), np.full((NX, NY), w[2])))
pw = np.abs((Aw * np.exp(1j * m.naive_phases())).sum())
for z, ang in [(int(a[i]), int(a[i + 1])) for i in range(0, len(a), 2)]:
    sl = slice_name(z, ang); g = get_slice(z, ang); t = m.true_layers(g)
    At = cachedA(sl, lambda: tr_A(*medium(g)))
    Zt = m.PROPS[int(g[m.TARGET])][0] * m.PROPS[int(g[m.TARGET])][1]
    ph = dict(naive=m.naive_phases(), oracle=-np.angle(At))
    bp = PCACHE / f"base_{sl}.npz"
    if bp.exists(): ph["ct"] = dict(np.load(bp))["ct"]
    else: ph["ct"] = -np.angle(cachedA(sl + "_ct", lambda: tr_A(*medium(ct_labels(g)))))
    ph["layered_true"] = -np.angle(cachedA(sl + "_layered_true", lambda: layered_A(t[:, [0, 1, 3]])))
    for k, rms in (("layered_e05", 0.5), ("layered_e10", 1.0)):
        est = t[:, [0, 1, 3]].copy(); est[:, 2] = np.maximum(est[:, 2] + error_field(rms, 0), 0.5)
        ph[k] = -np.angle(cachedA(sl + "_" + k, lambda: layered_A(est)))
    for k, p in ph.items():
        st = dict(at_target_pct=100 * np.abs((At * np.exp(1j * p)).sum()) * Zt / 1.5e6 / pw,
                  phase_err_vs_oracle_deg=phase_err_deg(p, ph["oracle"]))
        (OUT / f"{sl}_{k}.json").write_text(json.dumps(st)); print("2D", sl, k, st, flush=True)
