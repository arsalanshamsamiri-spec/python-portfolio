"""Hybrid source from the k-Wave 3D field (a02_skull3d/skull_power_<target>.npz): inside the k-Wave box use its
CW power density (resampled to our grid by box-voxel averaging, energy-conserving); outside the box keep the ray model."""
import sys, numpy as np, th3d as H
tgt = sys.argv[1] if len(sys.argv) > 1 else "centre"
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 2
d = np.load(f"/home/user/work/runs/a02_skull3d/skull_power_{tgt}.npz")
Q = d["Q_W_per_m3_per_Pa2"].astype(np.float64) * 1e12          # W/m3 per MPa^2
o = d["box_origin_ernie_voxel"]; dx = float(d["dx_mm"])
m = H.build_model(stride, verbose=False)
src = dict(np.load(f"src_s{stride}.npz"))
n = Q.shape[0]
j = np.arange(n)
X, Y, Z = np.meshgrid(o[0] + j * dx, o[1] + j * dx, o[2] + j * dx, indexing="ij")
ci = [np.round(c / stride).astype(np.int64) for c in (X, Y, Z)]
ok = np.all([(c >= 0) & (c < s) for c, s in zip(ci, m.shape)], axis=0)
flat = np.ravel_multi_index([c[ok] for c in ci], m.shape)
sumq = np.bincount(flat, weights=Q[ok], minlength=int(np.prod(m.shape)))
cnt = np.bincount(flat, minlength=int(np.prod(m.shape)))
cc = np.indices(m.shape).reshape(3, -1).T * stride        # cell centres, ernie mm
lo_, hi_ = o + stride / 2, o + (n - 1) * dx - stride / 2
full = np.all((cc >= lo_) & (cc <= hi_), axis=1) & (cnt > 0)   # cells fully inside the box
qk = np.zeros(int(np.prod(m.shape))); qk[cnt > 0] = sumq[cnt > 0] / cnt[cnt > 0]
qk = qk.reshape(m.shape); full = full.reshape(m.shape)
qr = src["q_c"].astype(np.float64)
hyb = np.where(full, qk, qr); hyb[~m.tissue] = 0
V = (stride * 1e-3) ** 3
for name, msk in (("bone", m.bone), ("brain", m.brain), ("scalp", m.scalp), ("ptv", m.ptv)):
    a = msk & full
    print(f"{name:6s} in box: k-Wave {qk[a].sum()*V:8.1f} W, ray {qr[a].sum()*V:8.1f} W per MPa^2; peak k-Wave {qk[a].max():.3g}, ray {qr[a].max():.3g}; "
          f"p99.9 k-Wave {np.percentile(qk[a],99.9):.3g}, ray {np.percentile(qr[a],99.9):.3g}")
print("bone outside the box (ray model kept): %.1f W" % (qr[m.bone & ~full].sum() * V))
print("k-Wave T = %.3f, element MPa for 1.2x26 = %.3f" % (float(d["transmission_T"]), float(d["element_MPa_for_1p2x26"])))
src["q_c"] = hyb.astype(np.float32)
np.savez_compressed(f"src_kw_{tgt}_s{stride}.npz", **src)
np.savez_compressed(f"results/kwave_vs_ray_{tgt}.npz", q_kwave=qk.astype(np.float32), q_ray=qr.astype(np.float32), box=full)
