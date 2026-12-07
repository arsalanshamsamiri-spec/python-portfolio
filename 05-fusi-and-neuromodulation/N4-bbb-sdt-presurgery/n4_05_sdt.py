"""
N4 step 5: sonodynamic therapy (5-ALA -> PpIX + ultrasound) for a 3 cm glioblastoma, helmet at 500 kHz.

Dose model (ASSUMPTION, simplest defensible): ROS dose D = PpIX_rel x Ispta x t (acoustic energy fluence through the
voxel times relative sensitiser level). Surviving fraction S = exp(-D / D0).
Calibration of D0 (the weak point, so it is Monte Carlo'd):
  Stummer case series on the Alpheus CV01 (PMC12113153 review): Isppa ~10 W/cm2 (~550 kPa, MI ~0.6), 12 min per site,
  oral 5-ALA 20 mg/kg; apoptosis markers but no reported complete necrosis; Alpheus phase 1/2 gave stable disease and
  longer survival, not shrinkage. So one 12-min Alpheus exposure kills a modest fraction:
  kill_ref ~ U(10%, 50%) per 12-min site (ASSUMPTION), duty cycle of that exposure ~ U(5%, 20%) (not published).
Helmet limits (all must hold):
  * peak pressure <= 0.55 MPa in situ (Alpheus class; MI 0.78 at 500 kHz, no microbubbles given)
  * tumour temperature rise <= 4 C (stay non-thermal), Pennes bioheat in a 1D sphere (brain k 0.51 W/m/K,
    perfusion 0.0083 /s (50 mL/100 g/min), rho c 3.6e6 J/m3/K; tumour perfusion x U(0.5,1.5)),
    absorption 2 alpha I with alpha = 0.6 dB/cm/MHz x 0.5 MHz (Goss/Duck)
  * skull rise <= 4 C: lumped model like A08 (tau 90 s), skull absorbs ~1.35 dB/cm (Pinton 2012 absorption only)
    of what enters bone, heated skull area 300 cm2 x 7 mm (full helmet footprint)
  * power through the skull: T_pow ~ U(0.06, 0.16) of element power reaches brain (T_eff^2 ~ 0.03-0.10 plus
    oblique losses; ernie ray model).
Coverage: the 3 cm tumour + 5 mm margin (4 cm sphere, 33.5 mL) is insonified as a whole (multi-focus raster /
defocused field), so every voxel gets the same Ispta; time per session is the same for every voxel.
Margin cells: infiltrating tumour cells beyond the enhancing rim carry ~0.3x the PpIX of the bulk (weak/vague
fluorescence in the margin; Stummer 2006-type surgical observations; ASSUMPTION 0.3).
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from n4_common import *

rng = np.random.default_rng(5)
ALPHA = ALPHA_BRAIN_DB_CM_MHZ * 0.5 * NP_PER_DB * 100     # Np/m
RHOC = 3.6e6; K = 0.51; W = 0.0083

def pennes_sphere(q_Wm3, R=0.02, perf=1.0, t_end=1200.0, rmax=0.08, nr=161):
    r = np.linspace(0, rmax, nr); dr = r[1] - r[0]
    T = np.zeros(nr); q = np.where(r <= R, q_Wm3, 0.0)
    wv = np.where(r <= R, W * perf, W)
    dt = 0.2 * dr ** 2 * RHOC / K
    nt = int(t_end / dt) + 1; out_t = []; out = []
    for n in range(nt):
        lap = np.zeros(nr)
        lap[1:-1] = (T[2:] - 2 * T[1:-1] + T[:-2]) / dr ** 2 + (T[2:] - T[:-2]) / (dr * r[1:-1])
        lap[0] = 6 * (T[1] - T[0]) / dr ** 2
        T = T + dt * (K * lap - wv * RHOC * T + q) / RHOC; T[-1] = 0
        if n % 50 == 0: out_t.append(n * dt); out.append(T[0])
    return np.array(out_t), np.array(out)

def skull_dT(P_el, t, tau=90.0):
    P_skull = P_el * 0.6 * (1 - np.exp(-1.35 * NP_PER_DB * 2 * 0.7))   # enters bone x absorbed in 7 mm (power: 2x amplitude Np)
    C = 1.9e3 * 1.3e3 * 300e-4 * 7e-3
    return P_skull * tau / C * (1 - np.exp(-t / tau))

if __name__ == "__main__":
    # unit-q temperature curves (q = 1 W/cm3 = 1e6 W/m3), linear in q
    tt, Tc1 = pennes_sphere(1e6, perf=1.0)
    _, Tc_lo = pennes_sphere(1e6, perf=0.5)
    _, Tc_hi = pennes_sphere(1e6, perf=1.5)
    dT_per_Ispta = lambda perf_curve, t: np.interp(t, tt, perf_curve) * (2 * ALPHA * 1e4) / 1e6   # per (W/cm2)
    A_cross = np.pi * 2.0 ** 2      # cm2, 4 cm sphere cross-section

    t_min = np.linspace(0, 60, 241); t_s = t_min * 60
    # central-parameter curves
    kill_ref, duty_ref = 0.30, 0.10
    Fref = 10.0 * duty_ref * 720    # J/cm2
    D0 = Fref / -np.log(1 - kill_ref)
    curves = {}
    for I in (0.25, 0.5, 1.0, 1.5, 2.0):
        dT = dT_per_Ispta(Tc1, t_s) * I
        P_el = I * A_cross / 0.11
        dTs = skull_dT(P_el, t_s)
        ok = (dT <= 4) & (dTs <= 4)
        curves[I] = dict(kill_bulk=1 - np.exp(-I * t_s / D0), kill_margin=1 - np.exp(-0.3 * I * t_s / D0), dT=dT, dTs=dTs, ok=ok)

    # Monte Carlo: best safe Ispta (<= limits at 20 min), kill at 20 min
    N = 4000; rows = []
    for i in range(N):
        kr = rng.uniform(0.10, 0.50); du = rng.uniform(0.05, 0.20); perf = rng.uniform(0.5, 1.5)
        Tp = rng.uniform(0.06, 0.16)
        curve = np.interp(perf, [0.5, 1.0, 1.5], [0, 1, 2])
        Tcur = Tc_lo if curve < 0.5 else (Tc1 if curve < 1.5 else Tc_hi)
        D0i = 10.0 * du * 720 / -np.log(1 - kr)
        t20 = 1200.0
        I_temp = 4.0 / dT_per_Ispta(Tcur, t20)
        I_skull = 4.0 / (skull_dT(1.0 * A_cross / Tp, t20))
        I_peak = (0.55e6) ** 2 / (2 * RHO * C) / 1e4 * 1.0     # W/cm2 Isppa at 0.55 MPa; Ispta <= Isppa (100% duty)
        I = min(I_temp, I_skull, I_peak)
        rows.append(dict(kill_ref=kr, duty_ref=du, perf=perf, T_pow=Tp, Ispta=I, limit=["tumour heat", "skull heat", "peak pressure"][int(np.argmin([I_temp, I_skull, I_peak]))],
                         kill_bulk_20=1 - np.exp(-I * t20 / D0i), kill_margin_20=1 - np.exp(-0.3 * I * t20 / D0i),
                         energy_J_cm3=I * t20 / 4.0))
    kb = np.array([r["kill_bulk_20"] for r in rows]); km = np.array([r["kill_margin_20"] for r in rows])
    Is = np.array([r["Ispta"] for r in rows])
    lim = {k: float(np.mean([r["limit"] == k for r in rows])) for k in ("tumour heat", "skull heat", "peak pressure")}
    summ = dict(Ispta_median=float(np.median(Is)), Ispta_p10=float(np.percentile(Is, 10)), Ispta_p90=float(np.percentile(Is, 90)),
                kill_bulk_20_median=float(np.median(kb)), kill_bulk_20_p10=float(np.percentile(kb, 10)), kill_bulk_20_p90=float(np.percentile(kb, 90)),
                kill_margin_20_median=float(np.median(km)), kill_margin_20_p10=float(np.percentile(km, 10)), kill_margin_20_p90=float(np.percentile(km, 90)),
                log10_kill_bulk_median=float(np.median(-np.log10(1 - kb))),
                delivered_energy_J_cm3_median=float(np.median([r["energy_J_cm3"] for r in rows])),
                limiting_factor_share=lim,
                exablate_DIPG_reference_J_cm3="190-444 (NCT05123534, PMC12113153)",
                p_bulk_kill_over_90pct=float(np.mean(kb > 0.9)), p_bulk_kill_over_99pct=float(np.mean(kb > 0.99)),
                element_power_W_at_median=float(np.median(Is) * A_cross / 0.11),
                tumour_dT_unit_20min_C_per_Wcm2=float(dT_per_Ispta(Tc1, 1200.0)))
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(RES / "sdt_summary.json", "w"), indent=1)

    # ---------- figure ----------
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.6))
    a = axs[0]
    cm = plt.cm.plasma
    for j, (I, c) in enumerate(curves.items()):
        col = cm(j / 5)
        a.plot(t_min, 100 * c["kill_bulk"], color=col, lw=2.2, label=f"Ispta {I} W/cm2 (bulk)")
        a.plot(t_min, 100 * c["kill_margin"], color=col, lw=1.2, ls="--")
        bad = ~c["ok"]
        if bad.any():
            t_bad = t_min[np.argmax(bad)]
            a.plot(t_bad, 100 * c["kill_bulk"][np.argmax(bad)], "x", color="k", ms=9, mew=2)
    a.axvline(20, color="k", ls=":", lw=1); a.text(20.5, 3, "20 min", fontsize=9)
    a.set_xlabel("session time (min)"); a.set_ylabel("tumour cells killed (%)")
    a.set_title("SDT kill vs time (central calibration)\nsolid = tumour bulk, dashed = infiltrating margin (0.3x PpIX)\nx = a heat limit (+4 C) is crossed")
    a.legend(fontsize=8, loc="lower right"); a.set_ylim(0, 100)
    a = axs[1]
    bins = np.linspace(0, 100, 41)
    a.hist(100 * kb, bins, color="#8e44ad", alpha=0.75, label=f"bulk: median {100*np.median(kb):.0f}% (10-90%: {100*np.percentile(kb,10):.0f}-{100*np.percentile(kb,90):.0f})")
    a.hist(100 * km, bins, color="#e9c46a", alpha=0.75, label=f"margin: median {100*np.median(km):.0f}% (10-90%: {100*np.percentile(km,10):.0f}-{100*np.percentile(km,90):.0f})")
    a.set_xlabel("cells killed in ONE 20-min session at the hottest safe setting (%)"); a.set_ylabel("simulated cases (of 4,000)")
    a.set_title("Monte Carlo over calibration, perfusion and skull\n(a 99% kill = 2 logs; GBM needs many more)")
    a.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "N4_fig4_sdt_kill_vs_time.png", dpi=200); plt.close(fig)

    # temperature figure (supporting)
    fig, a = plt.subplots(figsize=(7.5, 4.6))
    for I in (0.5, 1.0, 1.5, 2.0):
        a.plot(t_min, curves[I]["dT"], label=f"tumour centre, Ispta {I} W/cm2")
    for I in (1.0, 2.0):
        a.plot(t_min, curves[I]["dTs"], "--", label=f"skull (lumped), Ispta {I} W/cm2")
    a.axhline(4, color="k", ls=":"); a.set_xlabel("time (min)"); a.set_ylabel("temperature rise (C)")
    a.set_title("SDT heating check (4 cm treated sphere, Pennes)"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "N4_figS1_sdt_temperature.png", dpi=200); plt.close(fig)
