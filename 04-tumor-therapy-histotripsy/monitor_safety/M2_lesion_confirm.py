"""
Monitor M2: after each spot is treated, can the helmet tell 'destroyed' from 'not destroyed'?

Two ideas were tested.
(A) Acoustoelectric (AE) conductivity check: A06_ae_kill_check.py on ernie (2 mm grid). Results are read
    from results/A06_ae_kill_check_complex.csv and results/A06_ae_kill_check_envelope.csv.
(B) Ultrasound echo check with the helmet's own elements in pulse-echo mode at 500 kHz, comparing echoes from each
    spot before and after treatment. Two signs of liquefied tissue are reported in the histotripsy literature:
      * backscatter reduction: the fractionated region becomes hypoechoic, and the drop tracks the degree of
        fractionation (Hall et al. 2007 IEEE TUFFC 54:569; Wang et al. 2009 IEEE TUFFC 56:995)
      * echo decorrelation: the speckle pattern changes completely once the tissue structure is gone
        (the same idea as bubble-induced colour Doppler feedback, Macoskey et al. 2018 Ultrasound Med Biol)
    This is a statistical (Monte-Carlo) speckle model, not a wave simulation. Every number below is an ASSUMPTION
    and is swept:
      M_LOOKS   independent speckle looks per spot (transmit angles x sub-bands), default 16
      D_DB      backscatter drop of fully fractionated tissue, default 10 dB (sweep 3-20)
      SNR_DB    per-look echo SNR from a brain spot through the skull, after static-clutter subtraction, default 6 dB
      RHO0      echo correlation of untouched tissue between frames (pulsation, probe drift), default 0.9
    'Destroyed' = at least 90 % of the spot fractionated; 'not destroyed' = 50 % or less. Partial spots in between
    are counted separately.
"""
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(3)


def crandn(*s):
    return (rng.normal(0, 1, s) + 1j * rng.normal(0, 1, s)) / np.sqrt(2)


def simulate(f, M=16, D_DB=10.0, SNR_DB=6.0, RHO0=0.9, n=4000):
    """f: fraction fractionated per spot (array n). Returns statistics (decorrelation, log intensity ratio)."""
    f = np.broadcast_to(f, (n,))
    ns = 10 ** (-SNR_DB / 20)
    pre_t = crandn(n, M)                                       # tissue speckle before
    # untouched part: correlated with RHO0; fractionated part: new speckle, weaker by D_DB
    keep = RHO0 * pre_t + np.sqrt(1 - RHO0 ** 2) * crandn(n, M)
    lys = crandn(n, M) * 10 ** (-D_DB / 20)
    post_t = np.sqrt(1 - f)[:, None] * keep + np.sqrt(f)[:, None] * lys
    pre = pre_t + ns * crandn(n, M); post = post_t + ns * crandn(n, M)
    rho = np.abs((pre * post.conj()).sum(1)) / np.sqrt((np.abs(pre) ** 2).sum(1) * (np.abs(post) ** 2).sum(1))
    decor = 1 - rho
    dI = 10 * np.log10((np.abs(post) ** 2).mean(1) / (np.abs(pre) ** 2).mean(1))
    return decor, dI


def score(decor, dI):
    # combined: decorrelation (0..1) plus the intensity drop scaled to similar spread
    return decor - dI / 20.0


def roc(neg, pos):
    th = np.sort(np.r_[neg, pos])[::-1]
    tpr = np.r_[0, [(pos >= x).mean() for x in th], 1]; fpr = np.r_[0, [(neg >= x).mean() for x in th], 1]
    return fpr, tpr, np.trapezoid(tpr, fpr)


def run(M=16, D_DB=10.0, SNR_DB=6.0, RHO0=0.9, n=4000):
    fd = rng.uniform(0.9, 1.0, n); fn = rng.uniform(0.0, 0.5, n)
    out = {}
    d1, i1 = simulate(fd, M, D_DB, SNR_DB, RHO0, n); d0, i0 = simulate(fn, M, D_DB, SNR_DB, RHO0, n)
    for nm, a, b in (("decorrelation", d0, d1), ("backscatter_drop", -i0, -i1), ("combined", score(d0, i0), score(d1, i1))):
        fp, tp, auc = roc(a, b)
        thr = np.quantile(a, 0.99)                       # 1 % of undestroyed spots wrongly called 'destroyed'
        out[nm] = dict(AUC=auc, sens_at_1pct_false=(b > thr).mean(), roc=(fp, tp))
    return out


rows = []
base = run()
for nm, v in base.items():
    rows.append(dict(sweep="default", value="", statistic=nm, AUC=round(v["AUC"], 4), sens_at_1pct_false=round(v["sens_at_1pct_false"], 4)))
sweeps = {"M_LOOKS": [2, 4, 8, 16, 32, 64], "D_DB": [3, 6, 10, 15, 20], "SNR_DB": [-6, -3, 0, 3, 6, 10, 20], "RHO0": [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]}
kw = {"M_LOOKS": "M", "D_DB": "D_DB", "SNR_DB": "SNR_DB", "RHO0": "RHO0"}
sweep_res = {}
for p, vals in sweeps.items():
    sweep_res[p] = []
    for v in vals:
        r = run(**{kw[p]: v})
        sweep_res[p].append(r["combined"]["sens_at_1pct_false"])
        for nm in r:
            rows.append(dict(sweep=p, value=v, statistic=nm, AUC=round(r[nm]["AUC"], 4), sens_at_1pct_false=round(r[nm]["sens_at_1pct_false"], 4)))
# a 3 cm tumour has ~1,000 spots at 3 mm spacing: expected wrong calls
n_spots = int(4 / 3 * np.pi * 15 ** 3 / 3 ** 3)
miss = (1 - base["combined"]["sens_at_1pct_false"]) * n_spots
with open(HERE / "M2_lesion_confirm.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# AE results from A06
ae = []
for tag in ("complex", "envelope"):
    p = HERE / "results" / f"A06_ae_kill_check_{tag}.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            ae.append(dict(mode=tag, sigma=float(r["lesion_sigma"]), change_nV=float(r["change_max_nV"]),
                           base_nV=float(r["baseline_max_nV"]), sec=float(r["seconds_per_spot_SNR3"])))
json.dump(dict(base={k: dict(AUC=v["AUC"], sens=v["sens_at_1pct_false"]) for k, v in base.items()}, sweeps=sweep_res,
               n_spots=n_spots, expected_spots_flagged_for_retreat=miss, ae=ae), open(HERE / "M2_lesion_confirm.json", "w"), indent=1)
print(json.dumps(dict(base={k: dict(AUC=round(v["AUC"], 4), sens=round(v["sens_at_1pct_false"], 4)) for k, v in base.items()},
                      sweeps=sweep_res, n_spots=n_spots, miss=miss, ae=ae), indent=1))

plt.rcParams.update({"font.size": 13})
fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
cols = {"decorrelation": "#2f7bbf", "backscatter_drop": "#e0a03a", "combined": "#2a9d55"}
for nm, v in base.items():
    fp, tp = v["roc"]; axs[0].plot(fp, tp, color=cols[nm], lw=2.5, label=f"{nm.replace('_', ' ')} (AUC {v['AUC']:.3f})")
axs[0].plot([0, 1], [0, 1], "k:"); axs[0].set_xscale("symlog", linthresh=0.01); axs[0].set_xlim(0, 1)
axs[0].set_xlabel("undestroyed spots called 'destroyed'"); axs[0].set_ylabel("destroyed spots confirmed")
axs[0].set_title("Echo check per spot (default assumptions)"); axs[0].legend(fontsize=10, loc="lower right")
for p, ax_lbl in (("SNR_DB", "echo SNR through skull per look (dB)"), ("M_LOOKS", "looks per spot")):
    ax = axs[1] if p == "SNR_DB" else axs[2]
    ax.plot(sweeps[p], sweep_res[p], "o-", color="#2a9d55", lw=2.5)
    ax.set_xlabel(ax_lbl); ax.set_ylabel("destroyed spots confirmed\n(at 1 % false 'destroyed')"); ax.set_ylim(0, 1.03)
    if p == "M_LOOKS":
        ax.set_xscale("log", base=2)
    ax.grid(alpha=0.3)
axs[1].set_title("Needs a usable echo through the skull"); axs[2].set_title("More looks per spot = more certain")
ok = [a for a in ae if a["mode"] == "envelope" and a["sigma"] == 1.0]
fig.suptitle("Lesion confirmation: the echo check works in this model; the electrical (AE) check would need "
             f"{ok[0]['sec']/3600:.0f} h per spot" if ok else "Lesion confirmation", fontsize=14)
fig.tight_layout(); fig.savefig(HERE / "figures" / "M2_lesion_confirm_roc.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
for tag, c in (("complex", "#888"), ("envelope", "#c9563c")):
    a = [x for x in ae if x["mode"] == tag]
    if a:
        ax.semilogy([x["sigma"] for x in a], [x["sec"] / 3600 for x in a], "o-", color=c, lw=2.5,
                    label="phase-sensitive scan (A06 as written)" if tag == "complex" else "envelope / time-of-flight detection")
ax.axhline(1 / 3600 * 10, color="g", ls="--"); ax.text(0.52, 1 / 3600 * 14, "useful: < 10 s per spot", color="g")
ax.set_xlabel("assumed conductivity of liquefied lesion (S/m)\n(tumour = 0.35 S/m)"); ax.set_ylabel("hours per spot to see the change (SNR 3)")
ax.set_title("Acoustoelectric kill check is far too weak\n(1 mA, 1 MPa, Day 8 noise 6.3 nV/sqrt(Hz))", fontsize=13)
ax.legend(fontsize=10); fig.tight_layout(); fig.savefig(HERE / "figures" / "M2_ae_time_per_spot.png", dpi=200); plt.close(fig)
