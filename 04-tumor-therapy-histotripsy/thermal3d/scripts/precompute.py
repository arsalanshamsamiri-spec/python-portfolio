"""Precompute incoherent ray-traced power deposition (per 1 MPa element pressure, CW) for the positioner
centre and the 8 octant positions (+-10 mm in the helmet frame), plus focal kernel and steering gains."""
import sys, time, numpy as np, th3d as H
stride = int(sys.argv[1]) if len(sys.argv) > 1 else 2
nr = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
which = sys.argv[3] if len(sys.argv) > 3 else "all"
m = H.build_model(stride)
ax = m.axis; u = H.A.nrm(np.cross(ax, [0, 1.0, 0])); v = np.cross(ax, u)
B = np.c_[u, v, ax]                      # helmet frame -> voxel frame
shifts = {"c": np.zeros(3)}
if which == "all":
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                shifts[f"{'m' if sx<0 else 'p'}{'m' if sy<0 else 'p'}{'m' if sz<0 else 'p'}"] = B @ (10.0 * np.array([sx, sy, sz]))
out = {}; stats = {}
for k, sh in shifts.items():
    t0 = time.time()
    q, st = H.ray_source(m, sh, n_rays=nr, return_stats=True)
    out["q_" + k] = q.astype(np.float32); stats[k] = st
    print(k, f"{time.time()-t0:.0f}s", {a: round(b, 1) for a, b in st.items()}, flush=True)
V, p0 = H.focal_kernel()
g0, sg = H.steer_gain()
print("V_eff mm3", V * 1e9, "G", p0, "steer", sg.round(3))
np.savez_compressed(f"src_s{stride}.npz", B=B, V_eff=V, G=p0, steer=sg,
                    stats=np.array([[stats[k][a] for a in ("P_total", "P_bone", "P_brain", "P_scalp", "P_reflect", "P_ptv")] for k in shifts]),
                    keys=np.array(list(shifts)), **out)
