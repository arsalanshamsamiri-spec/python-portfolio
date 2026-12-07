"""N1 step 2b: thermal safety for each target (Pennes bioheat, two scales).

1) Whole head, 2 mm grid: every active element's beam is a bundle of 61 rays weighted by the disc
   far-field directivity D(theta)^2 (out to the first null). Rays are marched through ernie's labels;
   power lost to attenuation is deposited as heat (all attenuation counted as absorption = conservative;
   reflected power is dropped). Beams that cross the head heat the far-side skull too.
2) Focal brain, 0.5 mm grid: the coherent focal intensity from the corrected field (n1_targets pose npz).
Pennes: rho c dT/dt = div(k grad T) - w rho_b c_b T + Q, water bath at the scalp held at 37 C
(Dirichlet dT = 0). Time-averaged power over the session (duty x on-block fraction).
Thermal properties: IT'IS database v4.1 (Hasgall et al. 2022). Limits: ITRUSST (Aubry et al. 2025):
dT <= 2 C, CEM43 brain 2 min, bone 16 min, skin 21 min.
"""
import os, sys, time, csv
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy import ndimage
from scipy.special import j1
from n1_common import *
from n1_ray import props_arrays, K_W

DXT = 2.0  # mm thermal grid
# label: rho, c, k, perfusion (1/s)  -- IT'IS v4.1 (Hasgall 2022); perfusion mL/min/kg -> 1/s
TH = {
    1: (1041, 3583, 0.48, 212e-6 * 1041 / 60),     # WM
    2: (1045, 3696, 0.55, 763e-6 * 1045 / 60),     # GM
    3: (1007, 4096, 0.57, 0.0),                    # CSF
    4: (1908, 1313, 0.32, 10e-6 * 1908 / 60),      # cortical bone
    5: (1109, 3391, 0.37, 106e-6 * 1109 / 60),     # skin/scalp
    6: (1050, 3997, 0.59, 0.0),                    # eye (vitreous)
    9: (1050, 3617, 0.52, 763e-6 * 1045 / 60),     # blood (treated as perfused GM)
    10: (1090, 3421, 0.49, 37e-6 * 1090 / 60),     # muscle
    11: (1000, 4000, 0.026, 0.0),                  # air (insulating; rho c of tissue keeps the explicit step stable)
}
RHO_B, C_B = 1050, 3617
# session model per dose family: (duty within train, on-block fraction, session s)
SESSION = {"Chou": (0.05, 0.5, 1200), "Riis": (0.0075, 1.0, 1200), "Legon": (0.36, 1 / 6, 600),
           "Bancel": (0.05, 1.0, 600), "TBS": (0.10, 1.0, 80)}

lab, aff = load_ernie()
origin = aff[:3, 3]
PESS = os.environ.get("N1_PESS") == "1"
# pessimistic case: bone attenuation 15 dB/cm at 0.5 MHz (Riis, Webb & Kubanek 2022 slope 176 Np/m, lowest of 3 skulls)
c_l, rho_l, a_l = props_arrays(overrides={4: (2800, 1850, 15.0 / 0.5 ** 1.5)} if PESS else None)

# thermal grid: head bounding box
hv = np.array(np.nonzero(lab > 0))
lo, hi = hv.min(1) - 4, hv.max(1) + 5
sub = np.round(np.arange(lo[0], hi[0], DXT)).astype(int), np.round(np.arange(lo[1], hi[1], DXT)).astype(int), np.round(np.arange(lo[2], hi[2], DXT)).astype(int)
sub = tuple(np.clip(s, 0, n - 1) for s, n in zip(sub, lab.shape))
labT = lab[np.ix_(*sub)]
shapeT = labT.shape
originT = origin + np.array([s[0] for s in sub])
tissue = labT > 0
RHO = np.ones(shapeT); CC = np.ones(shapeT); KK = np.full(shapeT, 0.6); WB = np.zeros(shapeT)
for k_, (r, c, kk, w) in TH.items():
    m = labT == k_
    RHO[m], CC[m], KK[m], WB[m] = r, c, kk, w
print("thermal grid", shapeT, flush=True)


def ray_bundle(n_ring=(1, 6, 12, 18, 24)):
    """Directions (theta, phi) and weights for a disc beam out to the first null."""
    ka = K_W * EL_D_MM / 2 * 1e-3
    th_null = np.arcsin(min(3.8317 / ka, 1.0))
    th, ph, w = [], [], []
    rings = len(n_ring)
    for i, n in enumerate(n_ring):
        t = th_null * (i / (rings - 0.5)) if i else 0.0
        t_hi = th_null * min((i + 0.5) / (rings - 0.5), 1.0); t_lo = th_null * max((i - 0.5) / (rings - 0.5), 0)
        tt = np.linspace(t_lo, t_hi, 20)
        x = ka * np.sin(tt); D = np.where(x < 1e-6, 1, 2 * j1(x) / np.maximum(x, 1e-9))
        wr = np.trapezoid(D ** 2 * np.sin(tt), tt)
        for j in range(n):
            th.append(t); ph.append(2 * np.pi * j / n); w.append(wr / n)
    w = np.array(w); return np.array(th), np.array(ph), w / w.sum()


TH_R, PH_R, W_R = ray_bundle()


def deposit(el, nr, on, P_el, step=0.5, Lmax=280.0):
    """Heat deposition (W per thermal voxel) from all beams. P_el: time-averaged acoustic power per element (W)."""
    Q = np.zeros(shapeT)
    el, nr = el[on], nr[on]
    # build ray directions per element
    dirs, pw, org = [], [], []
    for e, n in zip(el, nr):
        a = np.cross(n, [0.3, 0.5, 0.8]); a /= np.linalg.norm(a); b = np.cross(n, a)
        d = (np.cos(TH_R)[:, None] * n + np.sin(TH_R)[:, None] * (np.cos(PH_R)[:, None] * a + np.sin(PH_R)[:, None] * b))
        dirs.append(d); pw.append(W_R * P_el); org.append(np.repeat(e[None], len(d), 0))
    dirs, pw, org = np.concatenate(dirs), np.concatenate(pw), np.concatenate(org)
    s = np.arange(0, Lmax, step)
    TIc = None
    for i in range(0, len(dirs), 1500):
        D, P, O = dirs[i:i + 1500], pw[i:i + 1500], org[i:i + 1500]
        pts = O[:, None, :] + D[:, None, :] * s[None, :, None]
        vi = subj_to_vox(pts.reshape(-1, 3), aff).T
        l = ndimage.map_coordinates(lab, vi, order=0, mode="constant", cval=0).reshape(pts.shape[:2])
        # interface intensity transmission (normal incidence)
        z = (rho_l * c_l)[l]
        TI = np.ones_like(z)
        TI[:, 1:] = 4 * z[:, 1:] * z[:, :-1] / (z[:, 1:] + z[:, :-1]) ** 2
        TI[l == 11] = 0.0
        loss = 2 * a_l[l] * step * 1e-3
        logI = np.cumsum(np.log(np.maximum(TI, 1e-12)) - loss, axis=1)
        I = P[:, None] * np.exp(logI)                       # power after step
        Ib = P[:, None] * np.exp(logI + loss)                # before attenuation in this step (after interface)
        dep = Ib - I
        # bin into thermal grid
        ti = np.round((pts.reshape(-1, 3) - originT) / DXT).astype(int)
        ok = np.all((ti >= 0) & (ti < np.array(shapeT)), 1) & (dep.ravel() > 0)
        np.add.at(Q, tuple(ti[ok].T), dep.ravel()[ok])
    return Q / (DXT * 1e-3) ** 3     # W/m^3


def pennes(Q, t_end, dx_mm, dt=None, rho=RHO, cc=CC, kk=KK, wb=WB, mask=tissue, record=None):
    """Explicit Pennes; returns (max dT field over time, time course at record indices)."""
    dx = dx_mm * 1e-3
    kap = kk / (rho * cc)
    if dt is None:
        dt = 0.8 * dx ** 2 / (6 * kap[mask].max())
    n = int(np.ceil(t_end / dt)); dt = t_end / n
    T = np.zeros(Q.shape); Tmax = np.zeros(Q.shape)
    src = Q / (rho * cc); perf = wb * RHO_B * C_B / (rho * cc)
    # harmonic-mean conductivities at faces
    kf = []
    for ax in range(3):
        k1 = kk; k2 = np.roll(kk, -1, ax)
        kf.append(2 * k1 * k2 / (k1 + k2 + 1e-12))
    rc = rho * cc * dx ** 2
    rec = []
    for it in range(n):
        div = np.zeros_like(T)
        for ax in range(3):
            flux = kf[ax] * (np.roll(T, -1, ax) - T)
            div += flux - np.roll(flux, 1, ax)
        T = T + dt * (div / rc + src - perf * T)
        T[~mask] = 0.0
        np.maximum(Tmax, T, out=Tmax)
        if record is not None:
            rec.append(T[record])
    return Tmax, (np.array(rec) if record is not None else None), dt


def cem43(dT_course, dt):
    Tabs = 37 + dT_course
    R = np.where(Tabs >= 43, 0.5, 0.25)
    return (R ** (43 - Tabs)).sum(0) * dt / 60


def main(only=None):
    import pandas as pd
    df = pd.read_csv(os.environ.get("N1_TARGETS_CSV", OUT / "targets_raw.csv"))
    rows = []
    t0 = time.time()
    for _, r in df.iterrows():
        ti = int(r["i"])
        if only and ti not in only:
            continue
        f = OUT / f"pose_{ti:02d}{os.environ.get('N1_POSE_SUFFIX', '')}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        el, nr, A = z["el"], z["nr"], z["A"]
        on = A > 0
        duty, block, t_sess = SESSION[r["dose_family"]]
        p0 = float(r["p0_need_corr_MPa"]) * 1e6
        if PESS:   # drive harder to make up the extra skull loss (same focal pressure)
            from n1_ray import ray_weights
            trd = dict(Ll=z["Ll"], ri=z["ri"], l1=z["l1"], l2=z["l2"], cosi=z["cosi"], blocked=z["blocked"], nr=len(el))
            _, An = ray_weights(trd); _, Ap = ray_weights(trd, c_l, rho_l, a_l)
            p0 *= An[on].sum() / max(Ap[on].sum(), 1e-12)
        I_face = p0 ** 2 / (2 * RHO_W * C_W)
        P_el = I_face * np.pi * (EL_D_MM / 2e3) ** 2 * duty * block
        Q = deposit(el, nr, on, P_el)
        # record course at hottest-Q voxel per tissue group
        groups = {"skull": np.isin(labT, BONE), "scalp": np.isin(labT, [5, 10]), "brain": np.isin(labT, [1, 2, 3, 9])}
        recs = {}
        for g_, m in groups.items():
            qq = np.where(m, Q, -1); recs[g_] = np.unravel_index(qq.argmax(), Q.shape)
        idxs = tuple(np.array([recs[g_][d] for g_ in groups]) for d in range(3))
        Tmax, course, dt = pennes(Q, t_sess, DXT, record=idxs)
        out = dict(i=ti, target=r["target"], session_s=t_sess, duty_eff=duty * block,
                   total_acoustic_power_W=round(P_el * on.sum() / max(duty * block, 1e-9), 2),
                   time_avg_power_W=round(P_el * on.sum(), 3))
        for k_, (g_, m) in enumerate(groups.items()):
            dTm = float(Tmax[m].max())
            # CEM43 at the hottest voxel of the group (max over the group's Tmax location course)
            loc = np.unravel_index(np.where(m, Tmax, -1).argmax(), Tmax.shape)
            out[f"dT_{g_}_C"] = round(dTm, 3)
        # focal brain heating on a 0.5 mm grid around the target (coherent focal intensity)
        pc = z["pc"].astype(float) * p0          # Pa
        a, zz = z["a"], z["z"]
        I = (pc ** 2 / (2 * 1046 * 1546)).reshape(len(a), len(a), len(zz)) * duty * block
        alpha_b = a_l[2]
        Qf = 2 * alpha_b * I
        # resample 0.75 mm field grid to a 0.5 mm grid by zoom
        Qf = ndimage.zoom(Qf, 1.5, order=1)
        shp = Qf.shape
        rho_ = np.full(shp, 1045.0); c_ = np.full(shp, 3696.0); k_ = np.full(shp, 0.53); w_ = np.full(shp, 0.0083)
        msk = np.ones(shp, bool); msk[[0, -1], :, :] = False; msk[:, [0, -1], :] = False; msk[:, :, [0, -1]] = False
        c0 = tuple(s // 2 for s in shp)
        Tf, cf, dtf = pennes(Qf, t_sess, 0.5, rho=rho_, cc=c_, kk=k_, wb=w_, mask=msk, record=c0)
        out["dT_focus_local_C"] = round(float(Tf.max()), 3)
        # brain focal total = local focal + whole-head brain rise at the target voxel
        tv = tuple(np.round((z["T"] - originT) / DXT).astype(int))
        out["dT_brain_at_target_C"] = round(float(Tmax[tv]) + float(Tf.max()), 3)
        out["dT_brain_max_C"] = round(max(out["dT_brain_C"], out["dT_brain_at_target_C"]), 3)
        # CEM43 upper bounds: hottest voxel course for each group
        for k_, g_ in enumerate(groups):
            out[f"CEM43_{g_}_min"] = float("%.2e" % cem43(course[:, k_], dt))
        out["CEM43_focus_min"] = float("%.2e" % cem43(cf + 0 * cf, dtf))
        # thermal headroom: max Isppa (at this duty) that keeps every dT <= 2 C
        worst = max(out["dT_skull_C"], out["dT_scalp_C"], out["dT_brain_max_C"])
        out["isppa_max_thermal_Wcm2"] = round(float(r["isppa_target"]) * 2.0 / max(worst, 1e-6), 1)
        rows.append(out)
        print(f"[{time.time()-t0:5.0f}s] {ti:2d} {r['target']:30s} P_avg {out['time_avg_power_W']:.3f} W  skull {out['dT_skull_C']:.3f} "
              f"scalp {out['dT_scalp_C']:.3f} brain {out['dT_brain_max_C']:.3f} (focus {out['dT_focus_local_C']:.3f})", flush=True)
        out["p0_used_MPa"] = round(p0 / 1e6, 4)
        if ti in (0, 20, 22, 36) and not PESS:
            np.savez_compressed(OUT / f"thermal_{ti:02d}.npz", Tmax=Tmax.astype(np.float32), labT=labT, originT=originT, T=z["T"])
    keys = list(rows[0].keys())
    with open(os.environ.get("N1_THERMAL_OUT", OUT / "thermal.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(x) for x in rows]


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or None)
