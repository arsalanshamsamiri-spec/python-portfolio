"""N1 validation 2: full-wave 2D k-Wave with ray phases from an IMPERFECT skull map.
Same slices/arc as n1_kwave2d.py. The skull map has per-element bone thickness error (sd 0.5 mm = Day 13
spec, 1.2 mm = Day 14 learned estimator) plus a global bone speed error (100 / 200 m/s), 3 random maps each."""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import numpy as np
import n1_kwave2d as K
from n1_ray import Volume, trace, ray_weights, OMEGA, K_W
from n1_common import mni_to_subject, TARGETS, OUT, BONE

rng = np.random.default_rng(5)
CASES = [(0.5, 100.0), (1.2, 200.0)]


def main(ti, plane, tilt, nrep=3):
    T = mni_to_subject(np.array(TARGETS[ti][1], float))[0]
    g, _, _ = K.slice_labels(T, plane)
    els = K.arc_elements(g, tilt); n = len(els)
    mask = np.zeros((K.NG, K.NG), bool); owner = {}
    for k, (_, pts, _) in enumerate(els):
        for q in pts:
            mask[q[0], q[1]] = True; owner[(q[0], q[1])] = k
    mpts = K.forder(mask); own = np.array([owner[(a, b)] for a, b in mpts])
    dt = 0.3 * K.DX / 2800.0; Nt = int(np.ceil(205e-6 / dt)); t = np.arange(Nt) * dt
    ramp = np.clip(t / (3 / K.F0), 0, 1)
    ctr = np.array([e[0] for e in els]); c = K.NG // 2
    r_el = np.linalg.norm(ctr - c, axis=1) * K.dxm * 1e-3
    vol = Volume(g[:, :, None].repeat(3, 2), K.dxm, (0, 0, -K.dxm))
    tr = trace(vol, np.c_[ctr * K.dxm, np.zeros(n)], np.array([c * K.dxm, c * K.dxm, 0.0]), step=0.25)
    tau, A = ray_weights(tr)
    Lb = tr["Ll"][:, list(BONE)].sum(1) * 1e-3
    med = K.medium_from(g)
    sig_w = ramp[None] * np.sin(2 * np.pi * K.F0 * t[None] + (K_W * r_el)[own][:, None])
    W = K.run(K.medium_from(g, True), mask, sig_w, Nt, dt)[c, c]
    out = dict(target=TARGETS[ti][0], plane=plane)
    for th_sd, c_sd in CASES:
        vals = []
        for rep in range(nrep):
            # spatially smooth thickness error along the arc (correlation ~2 elements)
            e = rng.standard_normal(n + 4); e = np.convolve(e, np.ones(3) / np.sqrt(3), "same")[2:-2] * th_sd * 1e-3
            ce = 2800 + rng.normal(0, c_sd)
            tau_est = tau + Lb * (1 / ce - 1 / 2800) + e * (1 / ce - 1 / 1546.0)
            ph = K_W * r_el + OMEGA * tau_est
            sig = ramp[None] * np.sin(2 * np.pi * K.F0 * t[None] + ph[own][:, None])
            f = K.run(K.medium_from(g), mask, sig, Nt, dt)
            vals.append(float(100 * f[c, c] / W))
        out[f"map_{th_sd}mm_at_target_pct"] = vals
        print(TARGETS[ti][0], th_sd, vals, flush=True)
    return out


if __name__ == "__main__":
    jobs = [(0, "sagittal", 0.0), (22, "coronal", 0.0), (20, "coronal", -30.0)]
    res = [main(*j) for j in jobs]
    json.dump(res, open(OUT / "kw2d_maperr.json", "w"), indent=1)
