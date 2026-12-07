"""Reciprocity sim: point source at a scatterer position, record broadband pulse on the array row.
python run_sim.py <grid hf|lf> <view> <skull|noskull> <depth_mm> [lat_mm]"""
import sys, time, warnings
from f1_common import *
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
warnings.filterwarnings("ignore")

gname, view, kind, depth = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
lat = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
G = GRIDS[gname]
tag = f"{gname}_{view}_{kind}_d{depth:02.0f}_l{lat:+03.0f}"
outf = DATA / f"rec_{tag}.npz"
if outf.exists():
    print("exists", tag); sys.exit()
fn = DATA / (f"slice_{gname}_{view}.npz" if kind == "skull" else f"slice_{gname}_{view}_noskull.npz")
S = dict(np.load(fn))
dx = G["dx_mm"] * 1e-3; nx, ny = G["nx"], G["ny"]
kg = kWaveGrid([nx, ny], [dx, dx])
cfl = 0.4
dt = cfl * dx / 2800.0
half_lat = ny // 2 * dx
tmax = (np.hypot(depth * 1e-3, half_lat + abs(lat) * 1e-3) + 6e-3) / 1450.0
t_pulse = np.arange(int(1e-5 / dt)) * dt
_, t0 = src_pulse(t_pulse, G["fpk"])
Nt = int(np.ceil((tmax + 2 * t0) / dt))
kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
med = kWaveMedium(sound_speed=S["c"].astype(float), density=S["rho"].astype(float),
                  alpha_coeff=S["alpha"].astype(float), alpha_power=ALPHA_POWER)
src = kSource()
m = np.zeros((nx, ny), bool)
sr = int(S["row0"]) + int(round(depth / G["dx_mm"])); sc = ny // 2 + int(round(lat / G["dx_mm"]))
m[sr, sc] = True
src.p_mask = m
p, _ = src_pulse(t, G["fpk"])
src.p = p[None, :]
mk = np.zeros((nx, ny), bool); mk[int(S["row0"]), :] = True
sen = kSensor(mask=mk, record=["p"])
t1 = time.time()
out = kspaceFirstOrder(kg, med, src, sen, pml_size=20, quiet=True, backend="cpp", num_threads=1)
rec = np.asarray(out["p"], dtype=np.float32)
if rec.shape[0] != Nt: rec = rec.T
np.savez_compressed(outf, rec=rec, dt=dt, t0=t0, fpk=G["fpk"], dx_mm=G["dx_mm"], depth=depth, lat=lat,
                    src_rc=(sr, sc), label_at_src=S["label"][sr, sc])
print(tag, "Nt", Nt, "%.0f s" % (time.time() - t1), "label at src", S["label"][sr, sc], flush=True)
