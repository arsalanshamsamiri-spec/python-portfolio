"""Step 4: Monte Carlo accuracy. Naive aiming vs skull-corrected aiming.

Per trial:
  skull phase screen  phi_i = sigma_phi * (smooth Gaussian field over the 594 elements, corr. length 20 mm)
  skull transmission  T_true = 0.40 * exp(N(0, 0.2))            (ASSUMPTION: +-20 % patient-to-patient)
  registration error  3D Gaussian per axis (sigma_reg)
  slow drift          per positioner block (random walk for naive; re-aimed each block when corrected)
  fast jitter         Gaussian blur 0.3 mm (ASSUMPTION; mask-fixed head)
Scenario numbers (sigma_phi) come from the project's own runs:
  naive              49 deg: phase error that gives the project's mean naive/oracle focal pressure ratio
                     (Day 13/14 table: 0.69; Lu et al. 2022 measured 48.4/72 = 0.67 through a human skull)
  naive_bad          93 deg: Day 9 3D ernie run, naive 9.8 % vs time reversal 35.8 % (ratio 0.27)
  echo_learned       66 deg: Day 14 learned echo map, 1.18 mm thickness error x 56 deg/mm (Day 13)
  echo_0p5mm         28 deg: Day 13b requirement, 0.5 mm thickness error x 56 deg/mm
  ct_time_reversal   14 deg: Day 13c CT skull model, mean phase error vs oracle 14 deg (4-22)
Naive = drive set from the planned T (no feedback), registration by neuronavigation (sigma 1.0 mm/axis,
  ASSUMPTION; Michigan reports 1-2 mm targeting accuracy), drift accumulates.
Corrected = phase correction + cavitation feedback (A09 controller ramps drive until the planned bubble
  level is reached, so peak loss and T error are compensated up to the 1 MPa element limit) + bubble-map
  re-aim (A05; residual 0.5 mm/axis, ASSUMPTION) each block.
"naive_feedback" = naive phases but WITH feedback and re-aim, to separate the two effects.
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, time
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter, shift as nd_shift
import hk_common as H
from hk2_planner import lattice, splat, grid_for, schedule, evaluate, block_gain_stats, h, xs, zs, Hm, G, SIZES, A_IDEAL

SCEN = {
    "naive":            dict(sig_phi=49, fb=False, reg=1.0, drift=0.15, reaim=False),
    "naive_bad":        dict(sig_phi=93, fb=False, reg=1.0, drift=0.15, reaim=False),
    "naive_feedback":   dict(sig_phi=49, fb=True,  reg=0.5, drift=0.2,  reaim=True),
    "echo_learned":     dict(sig_phi=66, fb=True,  reg=0.5, drift=0.2,  reaim=True),
    "echo_0p5mm":       dict(sig_phi=28, fb=True,  reg=0.5, drift=0.2,  reaim=True),
    "ct_time_reversal": dict(sig_phi=14, fb=True,  reg=0.5, drift=0.2,  reaim=True),
}
JITTER = 0.3; T_NOM = 0.40; T_CV = 0.2
best = np.load(H.OUT / "best_plans.npy", allow_pickle=True).item()
Lc = H.phase_screen_chol(20.0)
nx, nz = len(xs), len(zs)


def run(mod, D, scen, n_trials, seed, n0_factor=1.0, ppl_factor=1.5):
    rng = np.random.default_rng(seed)
    b = best[mod]; sc = SCEN[scen]; thr = H.MOD[mod]["p_t"]; n0 = H.MOD[mod]["n0"]
    R_ptv = D / 2 + 5; R_gtv = D / 2
    grid = grid_for(R_ptv); n, ax, r = grid
    ev = evaluate(mod, b["overdrive"], b["s_lat_mm"], b["s_ax_mm"], b["inset_mm"], R_ptv, R_gtv, grid=grid)
    ppl_req = ev["ppl_req_per_n0"] * n0 * ppl_factor
    plan = min([s for s in (schedule(mod, b["overdrive"], ev["n_spots"], ppl_req, T_NOM, blk, R_ptv=R_ptv) for blk in (10, 15, 20)) if s],
               key=lambda d: d["time_min"])
    blk = plan["block_mm"]; gmin = block_gain_stats(blk)[1]
    P = lattice(R_ptv, b["s_lat_mm"], b["s_ax_mm"], b["inset_mm"])
    bid = np.floor((P + 100) / blk).astype(int); _, binv = np.unique(bid, axis=0, return_inverse=True); binv = binv.ravel()
    nblk = binv.max() + 1
    edge = np.linalg.norm(P, axis=1) > (R_ptv - b["inset_mm"] - 1.5)
    f = ev["edge_boost"]
    wts = np.where(edge, f, 1.0)
    # mean pulses/spot x memory efficiency, split so edge spots get f x the interior dose
    neff_unit = plan["pulses_per_spot"] * plan["mem_eff"] * len(P) / (np.sum(~edge) + f * np.sum(edge))
    ptv = r <= R_ptv; gtv = r <= R_gtv; out = r > R_ptv; out2 = r > R_ptv + 2
    res = []
    for t in range(n_trials):
        phi = np.deg2rad(sc["sig_phi"]) * (Lc @ rng.standard_normal(Lc.shape[0]))
        f = (Hm @ np.exp(1j * phi).astype(np.complex64))
        a = (np.abs(f) / G).reshape(nx, nx, nz)
        amax = a.max(); ipk = np.unravel_index(a.argmax(), a.shape)
        pk_shift = np.array([xs[ipk[0]], xs[ipk[1]], zs[ipk[2]]])
        T_true = T_NOM * np.exp(rng.normal(0, T_CV))
        p_el_plan = b["overdrive"] * thr / (T_NOM * G)
        mult = 1.0; aborted = False
        if sc["fb"]:
            # feedback: raise the drive until the planned peak is reached (capped by the element limit)
            p_el = min(p_el_plan * (T_NOM / T_true) / amax, H.P_EL_MAX * gmin)
            peak = p_el * T_true * G * amax
            # if capped, the bubble map shows smaller clouds -> controller adds pulses to keep the dose
            v_now = H.p_cav(peak * a / amax, mod).sum(); v_plan = H.p_cav(b["overdrive"] * thr * A_IDEAL, mod).sum()
            mult = max(1.0, v_plan / max(v_now, 1e-9))
            if mult > 3.0:     # clouds < 1/3 of planned even at the 1 MPa element limit -> controller aborts
                aborted = True
            sch = None if aborted else schedule(mod, p_el * T_NOM * G / thr, ev["n_spots"], ppl_req * mult, T_NOM, blk, R_ptv=R_ptv)
            time_min = sch["time_min"] if sch else np.nan
            dT = sch["skull_dT_C"] if sch else np.nan
        else:
            peak = b["overdrive"] * thr * (T_true / T_NOM) * amax
            time_min = plan["time_min"]; dT = plan["skull_dT_C"]
        amp = peak * a / amax
        if sc["reaim"]:     # bubble map sees where the cloud really is and re-centres it
            amp = nd_shift(amp, (-pk_shift[0] / h, -pk_shift[1] / h, -pk_shift[2] / h), order=1, mode="constant")
        kern = gaussian_filter(H.p_cav(amp, mod), JITTER / h, mode="constant")
        reg = rng.normal(0, sc["reg"], 3)
        if sc["reaim"]:
            boff = rng.normal(0, sc["drift"], (nblk, 3))
        else:
            boff = np.cumsum(rng.normal(0, sc["drift"], (nblk, 3)), axis=0)
        Pt = P + reg + boff[binv]
        Dm = fftconvolve(splat(Pt, n, np.array([ax[0]] * 3), wts), kern, mode="same") * neff_unit * (0.0 if aborted else mult)
        S = np.exp(-Dm / (n0 * n0_factor))
        kill = S <= H.KILL_S
        res.append(dict(modality=mod, tumour_mm=D, scenario=scen, trial=t, sig_phi_deg=sc["sig_phi"],
                        focal_peak_rel=round(float(amax), 3), focus_shift_mm=round(float(np.linalg.norm(pk_shift)), 2),
                        T_true=round(T_true, 3), peak_MPa=round(float(peak), 2), reg_err_mm=round(float(np.linalg.norm(reg)), 2),
                        ptv_destroyed_pct=round(100 * kill[ptv].mean(), 2), gtv_destroyed_pct=round(100 * kill[gtv].mean(), 3),
                        complete_gtv_kill=bool(kill[gtv].mean() >= 0.999),
                        healthy_destroyed_mL=round(float((S[out] <= H.HEALTHY_S).sum() * h ** 3 / 1000), 3),
                        healthy_destroyed_beyond2mm_mL=round(float((S[out2] <= H.HEALTHY_S).sum() * h ** 3 / 1000), 3),
                        time_min=round(float(time_min), 2) if time_min == time_min else np.nan,
                        skull_dT_C=dT, pulses_per_spot=round(plan["pulses_per_spot"] * mult, 1), dose_mult=round(mult, 2), aborted=aborted, n0_factor=n0_factor, ppl_factor=ppl_factor))
    return res


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    mods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["intrinsic", "nanodroplet"]
    t0 = time.time(); rows = []
    for mod in mods:
        for D in SIZES:
            for scen in SCEN:
                rows += run(mod, D, scen, n_trials, seed=hash((mod, D, scen)) % 2 ** 31)
                last = rows[-n_trials:]
                print(f"{mod} {D}mm {scen:17s} PTV {np.mean([x['ptv_destroyed_pct'] for x in last]):6.2f}%  "
                      f"GTV {np.mean([x['gtv_destroyed_pct'] for x in last]):7.3f}%  P(complete) {np.mean([x['complete_gtv_kill'] for x in last]):.2f}  "
                      f"healthy {np.mean([x['healthy_destroyed_mL'] for x in last]):.2f} mL  t_med {np.nanmedian([x['time_min'] for x in last]):.1f} min abort {np.mean([x['aborted'] for x in last]):.2f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)
            H.A.write_csv(H.OUT / f"mc_{'_'.join(mods)}.csv", rows)
    # sensitivity: tissue twice as tough as assumed (n0 x2), and a robust plan with 1.5x pulses
    sens = []
    for mod in mods:
        for scen in ("naive", "ct_time_reversal"):
            for n0f, pf in ((1.0, 1.0), (1.0, 2.0), (2.0, 1.5), (2.0, 3.0)):
                sens += run(mod, 30, scen, max(10, n_trials // 2), seed=7, n0_factor=n0f, ppl_factor=pf)
                last = sens[-max(10, n_trials // 2):]
                print("SENS", mod, scen, n0f, pf, np.mean([x['complete_gtv_kill'] for x in last]), np.mean([x['gtv_destroyed_pct'] for x in last]), flush=True)
    H.A.write_csv(H.OUT / f"mc_sensitivity_{'_'.join(mods)}.csv", sens)
    print("done", time.time() - t0)
