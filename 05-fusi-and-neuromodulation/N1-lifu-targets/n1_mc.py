"""N1 step 3: Monte Carlo on skull properties and on skull-map accuracy.

For each target (pose from n1_targets.py) we redraw the *true* skull 500 times:
  c_bone ~ N(2750, 150) m/s, clipped 2350-3100 (skull mean speeds; Pichardo et al. 2011; ITRUSST benchmark 2800)
  rho_bone ~ N(1850, 100) kg/m3
  bone attenuation at 0.5 MHz ~ log-uniform 2.8-15 dB/cm (2.8 = Day 6 model; 15 = Riis, Webb & Kubanek 2022 measured slope)
  local heterogeneity: per-element bone speed jitter, sd 100 m/s, spatially correlated (20 mm on the shell)
  segmentation error of the true skull vs ernie labels: per-element bone path +-0.3 mm (sd)
  ray-model calibration vs 3D k-Wave: U(0.6, 0.9) (Day 9 check gave 0.74)
and aim with five strategies:
  naive (water) | perfect skull map | CT-grade map (thickness sd 0.25 mm, speed sd 100 m/s)
  | echo map at the Day 13 spec (0.5 mm, 100 m/s) | echo map at Day 14 accuracy (1.2 mm, 200 m/s).
Output: focal pressure gain at the target for each strategy, as distributions.
"""
import os, sys, csv
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from n1_common import *
from n1_ray import props_arrays, ray_weights, directivity, OMEGA, K_W

N = 500
rng = np.random.default_rng(11)
STRATS = [("naive", None), ("perfect map", (0.0, 0.0)), ("CT-grade map", (0.25, 100.0)),
          ("echo map 0.5 mm", (0.5, 100.0)), ("echo map 1.2 mm (Day 14)", (1.2, 200.0))]


def corr_noise(el, sd, corr_mm=20.0, n=1):
    """Spatially correlated Gaussian noise over element positions."""
    d = np.linalg.norm(el[:, None] - el[None], axis=2)
    C = np.exp(-0.5 * (d / corr_mm) ** 2) + 1e-6 * np.eye(len(el))
    Lc = np.linalg.cholesky(C)
    return sd * (Lc @ rng.standard_normal((len(el), n))).T


def run_target(ti):
    z = np.load(OUT / f"pose_{ti:02d}.npz")
    el, nr, T, A0 = z["el"], z["nr"], z["T"], z["A"]
    tr = dict(Ll=z["Ll"], ri=z["ri"], l1=z["l1"], l2=z["l2"], cosi=z["cosi"], blocked=z["blocked"], nr=len(el))
    on = A0 > 0
    D, r = directivity(el, nr, T[None])
    D, r = D[:, 0], r[:, 0] * 1e-3
    a = EL_D_MM / 2e3
    base = (K_W * a ** 2 / 2) / r * D               # water amplitude per element at target
    Gw = base.sum()
    Lb = tr["Ll"][:, list(BONE)].sum(1) * 1e-3       # m
    jit = corr_noise(el, 100.0, n=N)                 # m/s, per sample per element
    seg = corr_noise(el, 0.3e-3, n=N)                # m
    res = {s: np.zeros(N) for s, _ in STRATS}
    cal = rng.uniform(0.6, 0.9, N)
    c0, r0, a0 = props_arrays()
    for k in range(N):
        cb = float(np.clip(rng.normal(2750, 150), 2350, 3100))
        rb = float(np.clip(rng.normal(1850, 100), 1600, 2100))
        ab_db = float(np.exp(rng.uniform(np.log(2.8), np.log(15.0))))
        ov = {4: (cb, rb, ab_db / 0.5 ** 1.5)}
        c, rho, al = props_arrays(overrides=ov)
        tau, A = ray_weights(tr, c, rho, al)
        A = A * on
        # true extra delay from heterogeneity + segmentation error (bone replaces brain-like tissue)
        cb_loc = cb + jit[k]
        tau_true = tau + Lb * (1 / cb_loc - 1 / cb) + seg[k] * (1 / cb - 1 / 1546.0)
        for s, spec in STRATS:
            if spec is None:
                ph = np.zeros(len(el))
            else:
                th_sd, c_sd = spec
                c_est = cb + rng.normal(0, c_sd)
                th_err = corr_noise_cache[(ti, th_sd)][k] if th_sd > 0 else 0.0
                tau_est = (tau + Lb * (1 / c_est - 1 / cb) + th_err * (1 / c_est - 1 / 1546.0)) if th_sd > 0 or c_sd > 0 else tau_true
                ph = OMEGA * tau_est
            p = np.abs((base * A * np.exp(1j * (ph - OMEGA * tau_true))).sum())
            res[s][k] = p * cal[k]
    return Gw, res


corr_noise_cache = {}


def main(only=None):
    df = pd.read_csv(OUT / "targets_raw.csv")
    rows, allres = [], {}
    for _, r in df.iterrows():
        ti = int(r["i"])
        if only and ti not in only:
            continue
        if not (OUT / f"pose_{ti:02d}.npz").exists():
            continue
        el = np.load(OUT / f"pose_{ti:02d}.npz")["el"]
        for _, spec in STRATS:
            if spec and spec[0] > 0:
                corr_noise_cache[(ti, spec[0])] = corr_noise(el, spec[0] * 1e-3, n=N)
        Gw, res = run_target(ti)
        allres[ti] = res
        out = dict(i=ti, target=r["target"], gain_water=round(Gw, 1))
        for s, _ in STRATS:
            v = res[s]
            out[f"{s} median"] = round(float(np.median(v)), 1)
            out[f"{s} p5"] = round(float(np.percentile(v, 5)), 1)
            out[f"{s} p95"] = round(float(np.percentile(v, 95)), 1)
        for s, _ in STRATS[1:]:
            ratio = res[s] / res["naive"]
            out[f"{s} / naive median"] = round(float(np.median(ratio)), 2)
            out[f"{s} P(>=1.5x naive)"] = round(float((ratio >= 1.5).mean()), 2)
        rows.append(out)
        print(ti, r["target"], {s: round(float(np.median(res[s])), 1) for s, _ in STRATS}, flush=True)
    keys = list(rows[0].keys())
    with open(OUT / "montecarlo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(x) for x in rows]
    np.savez_compressed(OUT / "montecarlo_samples.npz", **{f"{ti}_{s}": v for ti, res in allres.items() for s, v in res.items()})


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or None)
