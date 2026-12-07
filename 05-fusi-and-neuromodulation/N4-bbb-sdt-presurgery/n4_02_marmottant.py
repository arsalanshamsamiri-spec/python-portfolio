"""
N4 step 2: microbubble physics with the Marmottant (2005) coated-bubble model at 500 kHz.

Marmottant P, et al. 2005 JASA 118:3499, Eq. 3:
  rho (R R'' + 3/2 R'^2) = (P0 + 2 s(R0)/R0)(R0/R)^(3k)(1 - 3k R'/c) - P0 - 2 s(R)/R - 4 mu R'/R - 4 ks R'/R^2 - Pac(t)
  s(R) = 0 (buckled, R < Rb), chi (R^2/Rb^2 - 1) (elastic), capped at s_water (ruptured)
Parameters: SonoVue fit (Marmottant 2005 Fig. 5): chi = 1 N/m, ks = 15e-9 kg/s, k = 1.095, Rb = R0 (s(R0) = 0).
Liquid: plasma-like mu = 1.5 mPa s (assumption; Marmottant used water 1 mPa s), rho 1050, c 1540.
Size distribution: Definity-like lognormal, number median radius 0.8 um, sigma_ln 0.45 (Definity label: mean
diameter 1.1-3.3 um). ASSUMPTION: Definity shell ~ SonoVue shell (both lipid).

Outputs per (R0, Pac): spectrum of the radiated pressure at 10 mm, levels at f/2, f, 2f, 1.5f, 2.5f and
broadband (median of non-harmonic bins), and Rmax/R0 (>= 2 = inertial, Flynn / Apfel & Holland 1991).
Validation: small-amplitude ODE resonance vs the analytic Marmottant linear resonance frequency.
"""
import numpy as np, json
from multiprocessing import Pool
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from n4_common import *

P0, RHO_L, C_L, MU = 101.3e3, 1050.0, 1540.0, 1.5e-3
CHI, KS, KAPPA, SW = 1.0, 15e-9, 1.095, 0.072
NCYC, NRAMP, NAN = 40, 4, 24            # cycles total, ramp cycles, analysed (last) cycles
FS_PER_CYC = 64

def sigma(R, Rb):
    return np.clip(CHI * (R * R / (Rb * Rb) - 1.0), 0.0, SW)

RB_FRAC = 1.0   # Rb = RB_FRAC * R0 ; 1.0 = buckled at rest (Marmottant SonoVue fit); <1 = pre-tensioned (elastic regime)

def rhs(t, y, R0, Pa, f):
    R, V = y
    Rb = RB_FRAC * R0
    if R < 0.02 * R0: R = 0.02 * R0
    env = min(1.0, t * f / NRAMP)
    pac = Pa * env * np.sin(2 * np.pi * f * t)
    pg = (P0 + 2 * sigma(R0, Rb) / R0) * (R0 / R) ** (3 * KAPPA) * (1 - 3 * KAPPA * V / C_L)
    acc = (pg - P0 - 2 * sigma(R, Rb) / R - 4 * MU * V / R - 4 * KS * V / R ** 2 - pac) / (RHO_L * R) - 1.5 * V * V / R
    return [V, acc]

def run(R0, Pa, f=F0, ncyc=NCYC):
    T = ncyc / f
    t_eval = np.arange(0, T, 1 / (f * FS_PER_CYC))
    sol = solve_ivp(rhs, (0, T), [R0, 0.0], args=(R0, Pa, f), method="LSODA", t_eval=t_eval,
                    rtol=1e-7, atol=[1e-12, 1e-6], max_step=1 / (f * 40))
    if not sol.success or sol.y.shape[1] < len(t_eval):
        return None
    R, V = sol.y
    acc = np.array([rhs(ti, [Ri, Vi], R0, Pa, f)[1] for ti, Ri, Vi in zip(sol.t, R, V)])
    ps = RHO_L * R / 10e-3 * (R * acc + 2 * V * V)          # radiated pressure at 10 mm (Pa)
    return sol.t, R, ps

def analyse(t, R, ps, R0, f=F0):
    n_an = NAN * FS_PER_CYC
    x = ps[-n_an:]; w = np.hanning(n_an)
    S = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
    fr = np.fft.rfftfreq(n_an, 1 / (f * FS_PER_CYC))
    def at(m): return S[np.argmin(abs(fr - m * f))]
    harm = np.zeros_like(fr, bool)
    for m in np.arange(0.5, 8.01, 0.5): harm |= abs(fr - m * f) < 0.15 * f
    bb = np.median(S[(~harm) & (fr > 0.2 * f) & (fr < 6 * f)])
    return dict(sub=at(0.5), fund=at(1), h2=at(2), uh15=at(1.5), uh25=at(2.5), bb=bb,
                rmax=R[-n_an:].max() / R0, spec=S, fr=fr)

R0S = np.array([0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 1.8, 2.2, 2.7, 3.3, 4.0]) * 1e-6
PAS = np.round(np.geomspace(0.02e6, 1.2e6, 26), -2)

def job(args):
    R0, Pa = args
    r = run(R0, Pa)
    if r is None:
        return (R0, Pa, None)
    a = analyse(*r, R0)
    a.pop("spec"); a.pop("fr")
    return (R0, Pa, {k: float(v) for k, v in a.items()})

def size_weights(R0s, med=0.8e-6, s=0.45):
    lr = np.log(R0s); edges = np.r_[lr[0] - (lr[1] - lr[0]) / 2, (lr[1:] + lr[:-1]) / 2, lr[-1] + (lr[-1] - lr[-2]) / 2]
    from scipy.stats import norm
    w = np.diff(norm.cdf(edges, np.log(med), s)); return w / w.sum()

def linear_resonance(R0):
    return 1 / (2 * np.pi * R0 * np.sqrt(RHO_L)) * np.sqrt(3 * KAPPA * P0 + 4 * CHI / R0)

if __name__ == "__main__":
    import time; t0 = time.time()
    jobs = [(r, p) for r in R0S for p in PAS]
    with Pool(2) as pool:
        out = pool.map(job, jobs, chunksize=4)
    print("ODE grid done in", round(time.time() - t0), "s")
    keys = ["sub", "fund", "h2", "uh15", "uh25", "bb", "rmax"]
    tab = {k: np.full((len(R0S), len(PAS)), np.nan) for k in keys}
    for (r, p, a) in out:
        i, j = list(R0S).index(r), list(PAS).index(p)
        if a is not None:
            for k in keys: tab[k][i, j] = a[k]
    np.savez(RES / "marmottant_table.npz", R0S=R0S, PAS=PAS, **tab)

    # population (incoherent energy sum, number weights), per bubble
    w = size_weights(R0S)
    pop = {k: np.sqrt(np.nansum(w[:, None] * tab[k] ** 2, axis=0)) for k in ["sub", "fund", "h2", "uh15", "uh25", "bb"]}
    frac_ic = np.nansum(w[:, None] * (tab["rmax"] >= 2.0), axis=0)
    np.savez(RES / "marmottant_population.npz", PAS=PAS, frac_ic=frac_ic, **pop)

    # validation: linear resonance
    val = []
    for R0 in (1.0e-6, 2.0e-6, 3.0e-6):
        fs = np.geomspace(0.5e6, 8e6, 30); amp = []
        for f in fs:
            r = run(R0, 2e3, f=f, ncyc=40)
            amp.append(np.ptp(r[1][-20 * FS_PER_CYC:]) / R0 if r else np.nan)
        fpk = fs[np.nanargmax(amp)]
        val.append(dict(R0_um=R0 * 1e6, f_res_ODE_MHz=round(fpk / 1e6, 2), f_res_analytic_MHz=round(linear_resonance(R0) / 1e6, 2)))
        print(val[-1])
    json.dump(val, open(RES / "marmottant_validation.json", "w"), indent=1)

    # thresholds
    def first(arr, thr):
        idx = np.nonzero(arr >= thr)[0]; return float(PAS[idx[0]]) if idx.size else None
    thr = dict(
        uh_onset_MPa=None, sub_onset_MPa=None,
        ic_1pct_MPa=first(frac_ic, 0.01) / 1e6 if first(frac_ic, 0.01) else None,
        ic_10pct_MPa=first(frac_ic, 0.10) / 1e6 if first(frac_ic, 0.10) else None)
    # ultraharmonic "onset": population UH level rises 20 dB above its small-signal floor-scaling
    base = pop["uh15"] / pop["fund"]
    thr["uh_onset_MPa"] = first(base / base[0], 10 ** (20 / 20)) / 1e6 if first(base / base[0], 10.0) else None
    bsub = pop["sub"] / pop["fund"]
    thr["sub_onset_MPa"] = first(bsub / bsub[0], 10.0) / 1e6 if first(bsub / bsub[0], 10.0) else None
    json.dump(thr, open(RES / "marmottant_thresholds.json", "w"), indent=1)
    print(thr)

    # ---------- figure: spectra vs pressure (population) + emission curves ----------
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    a = axs[0]
    cm = plt.cm.viridis
    shown = [0.05e6, 0.15e6, 0.3e6, 0.45e6, 0.6e6, 0.9e6]
    for k, Pa in enumerate(shown):
        specs = []
        for R0, wi in zip(R0S, w):
            r = run(R0, Pa)
            if r is None: continue
            an = analyse(*r, R0); specs.append(wi * an["spec"] ** 2); fr = an["fr"]
        S = np.sqrt(np.sum(specs, axis=0))
        a.plot(fr / 1e3, 20 * np.log10(S + 1e-9), color=cm(k / (len(shown) - 1)), lw=1.3, label=f"{Pa/1e6:.2f} MPa (MI {Pa/1e6/SQF:.2f})")
    for m, txt in ((0.5, "f/2"), (1.5, "1.5f"), (2.5, "2.5f")):
        a.axvline(m * F0 / 1e3, color="grey", ls=":", lw=0.8); a.text(m * F0 / 1e3, 5, txt, ha="center", fontsize=9)
    a.set_xlim(0, 2000); a.set_ylim(-110, 10)
    a.set_xlabel("frequency (kHz)"); a.set_ylabel("emitted pressure per bubble at 10 mm (dB re 1 Pa)")
    a.set_title("Bubble population emission spectra vs focal pressure\n(Marmottant model, Definity-like sizes, 500 kHz drive)")
    a.legend(fontsize=8, title="in-situ peak pressure")
    a = axs[1]
    for k, c, lab in (("fund", "k", "fundamental f"), ("h2", "#7f8c8d", "harmonic 2f"), ("sub", "#8e44ad", "subharmonic f/2"),
                      ("uh15", "#2a9d8f", "ultraharmonic 1.5f"), ("bb", "#c0392b", "broadband (inertial)")):
        a.loglog(PAS / 1e6, pop[k], color=c, lw=2, label=lab)
    a2 = a.twinx(); a2.semilogx(PAS / 1e6, 100 * frac_ic, "--", color="#e67e22", lw=1.8); a2.set_ylabel("% of bubbles inertial (Rmax/R0 >= 2)", color="#e67e22")
    a.axvspan(P_OPEN, P_DANGER, color="#2a9d8f", alpha=0.10)
    a.text(np.sqrt(P_OPEN * P_DANGER), 2e-4, "BBB window\nMI 0.46-0.8", ha="center", fontsize=9)
    a.set_xlabel("in-situ peak negative pressure (MPa)"); a.set_ylabel("emission per bubble at 10 mm (Pa)")
    a.set_title("What the helmet can listen for")
    a.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "N4_fig1_marmottant_spectra.png", dpi=200); plt.close(fig)
    print("total", round(time.time() - t0), "s")
