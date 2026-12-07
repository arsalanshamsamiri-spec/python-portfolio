"""Check the reciprocity shortcut in 2D against direct fire simulations (results/baselines.csv).
Pressure at the target for phases phi  =  |sum_i A_i e^{i phi_i}| * Z_target / Z_water, A_i = 500 kHz phasor of the
TR recording (virtual source at the target) through the TRUE slice; normalised by the same quantity in water with naive phases."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
TD = Path(__file__).resolve().parent
sys.path.insert(0, str(TD.parent))
from common import *


def tr_A(c, rho, a):
    mm = np.zeros((NX, NY), bool); mm[m.TARGET] = True
    rec = m.run(c, rho, a, mm, (m.RAMP * np.sin(2 * np.pi * m.F0 * m.T_F))[None, :], m.ARRAY_MASK, m.NT_F, m.DT)
    if rec.shape[0] != m.N_ELEMENTS: rec = rec.T
    win = m.T_F > m.T_F[-1] - 20 / m.F0
    return (rec[:, win] * np.exp(-1j * 2 * np.pi * m.F0 * m.T_F[win])[None, :]).sum(1)


C = TD / "cache2d"; C.mkdir(exist_ok=True)
z, ang = int(sys.argv[1]), int(sys.argv[2]); sl = slice_name(z, ang)
fw = C / "A_water.npy"
if not fw.exists():
    w = m.ASSUMED["water"]; np.save(fw, tr_A(np.full((NX, NY), w[0]), np.full((NX, NY), w[1]), np.full((NX, NY), w[2])))
ft = C / f"A_{sl}.npy"
g = get_slice(z, ang)
if not ft.exists(): np.save(ft, tr_A(*medium(g)))
Aw, At = np.load(fw), np.load(ft)
Zt = m.PROPS[int(g[m.TARGET])][0] * m.PROPS[int(g[m.TARGET])][1]
ph = baseline_phases(z, ang)
b = pd.read_csv(RESULTS / "baselines.csv"); b = b[b.slice == sl]
pw = np.abs((Aw * np.exp(1j * m.naive_phases())).sum())
out = {}
for k, p in ph.items():
    pred = 100 * np.abs((At * np.exp(1j * p)).sum()) * Zt / 1.5e6 / pw
    fire = float(b[b.method == k].at_target_pct.iloc[0]) if (b.method == k).any() else None
    out[k] = dict(reciprocity=round(pred, 2), fire=fire); print(sl, k, out[k], flush=True)
(C / f"validate_{sl}.json").write_text(json.dumps(out))
