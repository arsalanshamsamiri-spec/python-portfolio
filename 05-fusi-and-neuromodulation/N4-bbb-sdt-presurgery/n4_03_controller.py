"""
N4 step 3: closed-loop BBB opening with the helmet listening to its own bubbles.

Per sonication (Monte Carlo, 3000 per target per method):
  in-situ pressure = element pressure x GAIN_V31 x T_patient x phase-correction efficiency
  T_patient ~ lognormal(median = ernie ray-traced T_eff for that target, sigma_ln 0.30)  [inter-subject skull spread]
  phase-correction efficiency ~ U(0.75, 0.95)                                            [Day 13/14 skull mapping residual]
  bubbles in the focal volume N_b = 280 x lognormal(sigma_ln 0.5)
      (Definity 4 uL/kg (Lipsman 2018) x 1.2e10 bubbles/mL (label), 5 L blood, 4% blood volume, 10.5 uL focus)
  local bubble responsiveness g ~ lognormal(sigma_ln 0.12) (vessel size, bubble shell/size spread): bubbles behave as if
      the pressure were p*g. ASSUMPTION that both emissions AND bioeffects follow p*g, i.e. emissions predict bioeffects,
      as seen clinically (McDannold 2006 PMB; Chen 2025 Neurosurgery: emission AUC vs cfDNA R2 0.88).
  opening threshold MI ~ N(0.46, 0.03) (McDannold 2008); damage threshold MI ~ N(0.80, 0.05) (Day 15 assumption),
      both applied to p*g
Receive chain (passive cavitation detection through the skull):
  emission per bubble (Marmottant population curves, step 2) x sqrt(N_b) x (10 mm / 120 mm) x skull transmission at
  the emission frequency (skull loss 2.7 f + 10.6 f^2 dB/cm, Pinton 2012) x element sensitivity;
  noise 0.5 mPa/sqrt(Hz) per element (ASSUMPTION, typical low-noise PZT + LNA), 100 Hz FFT bins (10 ms bursts),
  coherent passive beamforming over N_rx receivers -> noise / sqrt(N_rx).
  Option RX-A: 64 of the 594 therapy elements used as receivers (500 kHz PZT, -6 dB bandwidth +-150 kHz).
  Option RX-B: 32 dedicated broadband receivers (flat 0.2-1.5 MHz), ~ $10-20k extra.
Methods:
  OL-atlas   : open loop, element pressure planned for MI 0.6 from the atlas/ernie T (no patient info)
  OL-mapped  : open loop, but T measured by skull echo mapping (error sigma_ln 0.10)
  CL-UH      : O'Reilly & Hynynen 2012-style: ramp x1.06 per 1 Hz burst until the 1.5f ultraharmonic is detected
               (SNR >= 3 in 2 consecutive bursts), then hold at k x that pressure; broadband interlock (also 2 consecutive
               bursts) halves the pressure. Back-off k is optimised here (O'Reilly used 50%).
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from n4_common import *

rng = np.random.default_rng(4)
pop = np.load(RES / "marmottant_population.npz")
PAS = pop["PAS"] / 1e6
anat = json.load(open(RES / "anatomy_targets.json"))

def interp_em(key, p):
    return np.exp(np.interp(np.log(np.maximum(p, PAS[0])), np.log(PAS), np.log(pop[key] + 1e-12)))

def skull_extra_loss(f_mhz, d_mm):   # amplitude factor relative to 0.5 MHz
    a = lambda f: (2.7 * f + 10.6 * f ** 2) * NP_PER_DB / 10   # Np/mm
    return np.exp(-(a(f_mhz) - a(0.5)) * d_mm)

def sens(f_mhz, rx):
    return 1.0 if rx == "B" else 2.0 ** (-((f_mhz - 0.5) / 0.15) ** 2)

NEP, BIN = 0.5e-3, 100.0
NRX = {"A": 64, "B": 32}

def rx_amp(key, f_mhz, p, Nb, T, d, rx):
    return interp_em(key, p) * np.sqrt(Nb) * (10 / 120) * T * skull_extra_loss(f_mhz, d) * sens(f_mhz, rx)

def noise(rx, nf):
    return NEP * nf * np.sqrt(BIN) / np.sqrt(NRX[rx])

def draw(tname, n):
    T0 = anat[tname]["T_eff"]
    return dict(T=T0 * np.exp(rng.normal(0, 0.30, n)), eff=rng.uniform(0.75, 0.95, n), Nb=280 * np.exp(rng.normal(0, 0.5, n)),
                mi_open=rng.normal(0.46, 0.03, n), mi_dmg=rng.normal(0.80, 0.05, n), g=np.exp(rng.normal(0, 0.12, n)), nf=np.exp(rng.normal(0, 0.35, n)),
                T0=T0, d=anat[tname]["mean_skull_mm"])

def sonicate(s, method, k=0.75, rx="B", n_burst=120, step=1.06, need=2, snr_thr=3.0, start_mi=None, cap_mi=None,
             mapped=False, trace_i=None):
    """Vectorised over all simulated patients in s. Returns (p_hold, p_max) arrays (MPa in situ) and a trace."""
    n_pt = len(s["T"]); G = GAIN_V31
    Tt = s["T"] * s["eff"]
    That = (s["T"] * np.exp(rng.normal(0, 0.10, n_pt)) if mapped else np.full(n_pt, s["T0"])) * 0.85
    if method == "OL":
        p = 0.6 * SQF / (G * That) * G * Tt; return p, p, None
    pe = (start_mi if start_mi else 0.10 / SQF) * SQF / (G * That)
    pe_cap = (cap_mi if cap_mi else 1.6 * 1.0) * SQF / (G * That)
    nz = noise(rx, s["nf"])
    hits = np.zeros(n_pt, int); bbh = np.zeros(n_pt, int); held = np.zeros(n_pt, bool); pmax = np.zeros(n_pt); tr = []
    for b in range(n_burst):
        p = pe * G * Tt; pmax = np.maximum(pmax, p)
        uh = rx_amp("uh15", 0.75, p * s["g"], s["Nb"], s["T"], s["d"], rx) + nz * np.abs(rng.normal(size=n_pt))
        bb = rx_amp("bb", 1.25, p * s["g"], s["Nb"], s["T"], s["d"], rx) + nz * np.abs(rng.normal(size=n_pt))
        snr_uh, snr_bb = uh / nz, bb / nz
        if trace_i is not None: tr.append((b, p[trace_i], snr_uh[trace_i], snr_bb[trace_i], held[trace_i]))
        bbh = np.where(snr_bb >= 3, bbh + 1, 0)
        bbhit = bbh >= 2                     # 2 consecutive bursts (false-alarm control: single-burst |z|>3 happens 0.27%/burst)
        bbh = np.where(bbhit, 0, bbh)
        pe = np.where(bbhit, pe * 0.5, pe); held |= bbhit
        ramp = ~held
        hits = np.where(ramp & (snr_uh >= snr_thr), hits + 1, 0)
        det = ramp & (hits >= need)
        pe = np.where(det, pe * k, pe); held |= det
        ramp = ~held
        pe = np.where(ramp, np.minimum(pe * step, pe_cap), pe)
        atcap = ramp & (pe >= pe_cap)
        if cap_mi:      # model/skull-map guided: hold at the planned ceiling
            held |= atcap
        else:           # classic: no signal by the cap -> stop (fail safe)
            pe = np.where(atcap, 0.0, pe); held |= atcap
    return pe * G * Tt, pmax, tr

def outcome(s, ph, pm):
    return ph * s["g"] >= s["mi_open"] * SQF, pm * s["g"] >= s["mi_dmg"] * SQF


def evaluate(s, **kw):
    ph, pm, _ = sonicate(s, **kw)
    op, dm = outcome(s, ph, pm)
    return op, dm, ph

if __name__ == "__main__":
    import itertools, csv
    N = 4000
    # ---- 1) tune on a TRAINING set (hippocampus), test on fresh draws for every target ----
    s_tr = draw("hippocampus_L", 3000)
    tune = []
    for k, step, need, cap in itertools.product([0.6, 0.7, 0.75, 0.8, 0.85, 0.9], [1.03, 1.06], [1, 2], [None, 0.55, 0.6, 0.65, 0.7]):
        kw = dict(method="CL", k=k, step=step, need=need, rx="B", mapped=cap is not None, cap_mi=cap,
                  start_mi=0.3 if cap else None, snr_thr=3.0)
        op, dm, _ = evaluate(s_tr, **kw)
        tune.append(dict(k=k, step=step, need=need, cap_mi=cap, p_safe_open=float((op & ~dm).mean()), p_damage=float(dm.mean())))
    json.dump(tune, open(RES / "controller_tuning.json", "w"), indent=1)
    best_classic = max([t for t in tune if t["cap_mi"] is None], key=lambda r: r["p_safe_open"])
    best_mapped = max([t for t in tune if t["cap_mi"] is not None], key=lambda r: r["p_safe_open"])
    print("best classic", best_classic); print("best map-guided", best_mapped)
    bc, bm = best_classic, best_mapped
    METHODS = [
        ("Open loop, atlas skull", dict(method="OL", mapped=False)),
        ("Open loop, skull echo map", dict(method="OL", mapped=True)),
        ("Closed loop, O'Reilly rule (50%)", dict(method="CL", k=0.5, step=1.06, need=2, rx="B")),
        (f"Closed loop tuned, therapy elements listen", dict(method="CL", k=bc["k"], step=bc["step"], need=bc["need"], rx="A")),
        (f"Closed loop tuned, broadband receivers", dict(method="CL", k=bc["k"], step=bc["step"], need=bc["need"], rx="B")),
        (f"Skull map + closed loop (proposed)", dict(method="CL", k=bm["k"], step=bm["step"], need=bm["need"], rx="B",
                                                     mapped=True, cap_mi=bm["cap_mi"], start_mi=0.3)),
    ]
    rows = []
    for tname in TARGETS:
        s = draw(tname, N)
        for mname, kw in METHODS:
            op, dm, ph = evaluate(s, **kw)
            sso = op & ~dm; p = sso.mean()
            rows.append(dict(target=tname, method=mname, p_safe_open=round(float(p), 3), ci95=round(float(1.96 * np.sqrt(p * (1 - p) / N)), 3),
                             p_open=round(float(op.mean()), 3), p_damage_risk=round(float(dm.mean()), 3),
                             p_no_effect=round(float((~op & ~dm).mean()), 3), median_hold_MPa=round(float(np.median(ph)), 3),
                             median_hold_MI=round(float(np.median(ph) / SQF), 3)))
            print(rows[-1])
    json.dump(dict(best_classic=bc, best_mapped=bm, rows=rows), open(RES / "controller_mc.json", "w"), indent=1)
    with open(RES / "N4_bbb_controller_mc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # ---------- figure: controller trace (proposed method, typical patient) ----------
    s = draw("hippocampus_L", 1); s["T"][0] = s["T0"]; s["Nb"][0] = 280; s["nf"][0] = 1; s["eff"][0] = 0.85
    kw = dict(METHODS[-1][1]); kw.pop("method")
    _, _, tr = sonicate(s, "CL", n_burst=60, trace_i=0, **kw)
    s2 = draw("hippocampus_L", 1); s2["T"][0] = s2["T0"]; s2["Nb"][0] = 280; s2["nf"][0] = 1; s2["eff"][0] = 0.85
    _, _, tr2 = sonicate(s2, "CL", n_burst=60, trace_i=0, k=0.5, step=1.06, need=2, rx="B")
    tr, tr2 = np.array(tr, float), np.array(tr2, float)
    fig, axs = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)
    a = axs[0]
    a.plot(tr2[:, 0], tr2[:, 1], "s-", ms=3, c="#f4a261", label="classic ramp, back off to 50% (O'Reilly 2012 rule)")
    a.plot(tr[:, 0], tr[:, 1], "o-", ms=3, c="k", label="proposed: start from skull map, small steps, ceiling")
    a.axhspan(0.46 * SQF, 0.8 * SQF, color="#2a9d8f", alpha=0.12, label="BBB window (MI 0.46-0.8)")
    a.axhline(0.8 * SQF, color="#c0392b", ls="--", lw=1, label="damage risk (MI 0.8)")
    a.set_ylabel("in-situ pressure (MPa)"); a.legend(fontsize=8.5, loc="lower right")
    a.set_title("Closed-loop BBB opening at the hippocampus (10 ms bursts, 1 per second)")
    a = axs[1]
    a.semilogy(tr[:, 0], np.maximum(tr[:, 2], 0.05), c="#2a9d8f", lw=2, label="proposed: ultraharmonic 1.5f SNR")
    a.semilogy(tr2[:, 0], np.maximum(tr2[:, 2], 0.05), c="#f4a261", lw=1.5, label="classic: ultraharmonic 1.5f SNR")
    a.semilogy(tr[:, 0], np.maximum(tr[:, 3], 0.05), c="#c0392b", lw=1.2, label="broadband SNR (interlock)")
    a.axhline(3, color="grey", ls=":", label="detect at SNR 3")
    a.set_xlabel("burst number (= seconds)"); a.set_ylabel("received SNR through skull"); a.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG / "N4_fig2_controller_trace.png", dpi=200); plt.close(fig)

    # ---------- figure: safe-opening probability per target ----------
    fig, a = plt.subplots(figsize=(13, 5.8))
    mn = [m for m, _ in METHODS]; x = np.arange(len(TARGETS)); wdt = 0.135
    cols = ["#bdc3c7", "#95a5a6", "#f4a261", "#e9c46a", "#8ab17d", "#2a9d8f"]
    for j, m in enumerate(mn):
        v = [next(r for r in rows if r["target"] == t and r["method"] == m) for t in TARGETS]
        xs = x + (j - 2.5) * wdt
        a.bar(xs, [100 * r["p_safe_open"] for r in v], wdt, color=cols[j], label=m, yerr=[100 * r["ci95"] for r in v], capsize=2)
        for xi, r in zip(xs, v):
            a.text(xi, 100 * r["p_safe_open"] + 2.5, f"{100*r['p_safe_open']:.0f}", ha="center", fontsize=8)
            a.text(xi, -9, f"{100*r['p_damage_risk']:.0f}", ha="center", fontsize=7.5, color="#c0392b")
    a.text(-0.55, -9, "risk %", fontsize=7.5, color="#c0392b", ha="right")
    a.set_xticks(x); a.set_xticklabels([f"{NICE[t]}\nskull transmission {anat[t]['T_eff']:.2f}" for t in TARGETS])
    a.tick_params(axis="x", pad=18)
    a.set_ylabel("% sonications that open the BBB\nwith no damage-level pressure"); a.set_ylim(-12, 115)
    a.set_title("Safe BBB opening per sonication (4,000 simulated patients per bar, 95% CI); red = % reaching damage-level pressure")
    a.legend(fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout(); fig.savefig(FIG / "N4_fig3_safe_opening_probability.png", dpi=200); plt.close(fig)
