"""python run_helmet.py <skull|noskull> <scatter key>"""
import sys, time, warnings
from helmet_common import *
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
warnings.filterwarnings("ignore")
kind, key = sys.argv[1], sys.argv[2]
outf = DATA / f"helm_{kind}_{key}.npz"
if outf.exists(): sys.exit()
fn = DATA / "helm_slice.npz"
if not fn.exists():
    S = cut_coronal(); np.savez_compressed(fn, **S)
S = dict(np.load(fn))
if kind == "noskull":
    g = S["label"]; head = ndimage.binary_fill_holes(g > 0)
    m = head & ~np.isin(g, [1, 2, 3, 9]); m = ndimage.binary_dilation(m, iterations=4) & head
    for k, v in zip(["c", "rho", "alpha"], BRAIN_PROP): S[k][m] = v
faces, cen = element_faces()
mk = np.zeros((NXH, NYH), bool)
for f in faces: mk[f[:, 0], f[:, 1]] = True
dx = DXH * 1e-3
kg = kWaveGrid([NXH, NYH], [dx, dx]); dt = 0.4 * dx / 2800
xs, zs = SCAT_H[key]
sr, sc = [int(round(v)) for v in rc_of(xs, zs)]
dmax = np.hypot(cen[:, 0] - xs, cen[:, 1] - zs).max() * 1e-3
_, t0 = src_pulse(np.arange(10), 0.5e6)
Nt = int(np.ceil((dmax / 1450 + 2 * t0 + 4e-6) / dt)); kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
med = kWaveMedium(sound_speed=S["c"].astype(float), density=S["rho"].astype(float), alpha_coeff=S["alpha"].astype(float), alpha_power=ALPHA_POWER)
src = kSource(); m = np.zeros((NXH, NYH), bool); m[sr, sc] = True; src.p_mask = m
p, _ = src_pulse(t, 0.5e6); src.p = p[None]
t1 = time.time()
out = kspaceFirstOrder(kg, med, src, kSensor(mask=mk, record=["p"]), pml_size=20, quiet=True, backend="cpp", num_threads=1)
rec = np.asarray(out["p"], np.float32); rec = rec if rec.shape[0] == Nt else rec.T
# sensor order is column-major (Fortran) over the mask
order = np.argwhere(mk.T)[:, ::-1]           # (row, col) in F order
idx = {tuple(rc): k for k, rc in enumerate(order)}
E = np.stack([rec[:, [idx[tuple(rc)] for rc in f]].mean(1) for f in faces])
np.savez_compressed(outf, E=E, dt=dt, fpk=0.5e6, src_rc=(sr, sc), lab=S["label"][sr, sc])
print("helmet", kind, key, Nt, "%.0f s" % (time.time() - t1), flush=True)
