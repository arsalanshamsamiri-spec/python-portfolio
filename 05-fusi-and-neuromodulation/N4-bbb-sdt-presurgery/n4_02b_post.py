"""N4 step 2b: post-process the Marmottant grid (NaN = solver blow-up in violent collapse -> inertial),
smooth population curves, thresholds, and validate the ODE against the analytic linear resonance
(Marmottant 2005 Eq. 6) in the elastic state."""
import json, numpy as np
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import n4_02_marmottant as M
from n4_common import *

d = dict(np.load(RES / "marmottant_table.npz"))
PAS, R0S = d["PAS"], d["R0S"]
nanm = np.isnan(d["rmax"])
d["rmax"][nanm] = 10.0
for k in ["sub", "fund", "h2", "uh15", "uh25", "bb"]:
    a = d[k]
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if np.isnan(a[i, j]): a[i, j] = a[i, j - 1] if j > 0 else 0
w = M.size_weights(R0S)
pop = {k: np.sqrt(np.sum(w[:, None] * d[k] ** 2, axis=0)) for k in ["sub", "fund", "h2", "uh15", "uh25", "bb"]}
pop_s = {k: 10 ** median_filter(np.log10(v + 1e-12), size=3, mode="nearest") for k, v in pop.items()}
frac_ic = np.sum(w[:, None] * (d["rmax"] >= 2.0), axis=0)
np.savez(RES / "marmottant_population.npz", PAS=PAS, frac_ic=frac_ic, nan_cells=int(nanm.sum()), **{k: pop_s[k] for k in pop_s},
         **{k + "_raw": pop[k] for k in pop})
def first(arr, thr):
    i = np.nonzero(arr >= thr)[0]; return float(PAS[i[0]] / 1e6) if i.size else None
thr = dict(ic_1pct_MPa=first(frac_ic, 0.01), ic_10pct_MPa=first(frac_ic, 0.10), ic_50pct_MPa=first(frac_ic, 0.5),
           uh15_jump_MPa=first(pop_s["uh15"], 1e-2), sub_jump_MPa=first(pop_s["sub"], 1e-2), bb_jump_MPa=first(pop_s["bb"], 1e-2),
           solver_blowups=int(nanm.sum()))
print(thr); json.dump(thr, open(RES / "marmottant_thresholds.json", "w"), indent=1)

# validation in the elastic state (sigma0 = 0.02 N/m), plus a check with low damping
val = []
s0 = 0.02
M.RB_FRAC = 1 / np.sqrt(1 + s0 / M.CHI)
for R0 in (1.0e-6, 2.0e-6, 3.0e-6):
    f_an = 1 / (2 * np.pi * R0 * np.sqrt(M.RHO_L)) * np.sqrt(3 * M.KAPPA * M.P0 + (3 * M.KAPPA - 1) * 2 * s0 / R0 + 4 * M.CHI / R0)
    fs = np.geomspace(0.4 * f_an, 2.0 * f_an, 41); amp = []
    for f in fs:
        r = M.run(R0, 1e3, f=f, ncyc=60)
        amp.append(np.ptp(r[1][-20 * M.FS_PER_CYC:]) / R0 if r else np.nan)
    amp = np.array(amp); fpk = fs[np.nanargmax(amp)]
    val.append(dict(R0_um=R0 * 1e6, f_res_ODE_MHz=round(fpk / 1e6, 2), f_res_analytic_MHz=round(f_an / 1e6, 2),
                    err_pct=round(100 * (fpk - f_an) / f_an, 1)))
    print(val[-1])
M.RB_FRAC = 1.0
json.dump(val, open(RES / "marmottant_validation.json", "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
a = axs[0]
cm = plt.cm.viridis
shown = [0.05e6, 0.15e6, 0.3e6, 0.45e6, 0.6e6, 0.9e6]
for k, Pa in enumerate(shown):
    specs = []
    for R0, wi in zip(R0S, w):
        r = M.run(R0, Pa)
        if r is None: continue
        an = M.analyse(*r, R0); specs.append(wi * an["spec"] ** 2); fr = an["fr"]
    S = np.sqrt(np.sum(specs, axis=0))
    a.plot(fr / 1e3, 20 * np.log10(S + 1e-9), color=cm(k / (len(shown) - 1)), lw=1.3, label=f"{Pa/1e6:.2f} MPa (MI {Pa/1e6/SQF:.2f})")
for m, txt in ((0.5, "f/2"), (1.5, "1.5f"), (2.5, "2.5f")):
    a.axvline(m * F0 / 1e3, color="grey", ls=":", lw=0.8); a.text(m * F0 / 1e3, 38, txt, ha="center", fontsize=10)
a.set_xlim(0, 2000); a.set_ylim(-110, 45)
a.set_xlabel("frequency (kHz)"); a.set_ylabel("emission per bubble at 10 mm (dB re 1 Pa)")
a.set_title("Bubble cloud spectrum vs focal pressure\n(Marmottant model, Definity-like sizes, 500 kHz)")
a.legend(fontsize=8, title="in-situ peak pressure")
a = axs[1]
for k, c, lab in (("fund", "k", "fundamental f"), ("h2", "#7f8c8d", "harmonic 2f"), ("sub", "#8e44ad", "subharmonic f/2"),
                  ("uh15", "#2a9d8f", "ultraharmonic 1.5f"), ("bb", "#c0392b", "broadband")):
    a.loglog(PAS / 1e6, pop_s[k], color=c, lw=2, label=lab)
a2 = a.twinx(); a2.semilogx(PAS / 1e6, 100 * frac_ic, "--", color="#e67e22", lw=1.8)
a2.set_ylabel("% bubbles with Rmax/R0 >= 2 (dashed)", color="#e67e22"); a2.set_ylim(0, 105)
a.axvspan(P_OPEN, P_DANGER, color="#2a9d8f", alpha=0.10)
a.text(np.sqrt(P_OPEN * P_DANGER), 3e-5, "BBB window\nMI 0.46-0.8", ha="center", fontsize=9)
a.set_ylim(1e-6, 1e3)
a.set_xlabel("in-situ peak negative pressure (MPa)"); a.set_ylabel("emission per bubble at 10 mm (Pa)")
a.set_title("What the helmet listens for: ultraharmonic jumps\njust inside the window, broadband just above it")
a.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "N4_fig1_marmottant_spectra.png", dpi=200); plt.close(fig)
