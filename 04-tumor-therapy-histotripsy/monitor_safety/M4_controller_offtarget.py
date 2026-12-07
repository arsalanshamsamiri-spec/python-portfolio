"""
Monitor M4: the full monitoring loop, 2000 simulated 20-minute treatments.
What is the chance of ANY off-target damage per session?

Inputs (from the other scripts in this folder, so nothing is re-tuned here):
  M1_detection_stats.json : PAM stray-bubble statistic through ernie's skull (k-Wave), per stray loudness,
                            for naive / skull-corrected / imperfect-skull-model beamforming
  M1_localisation.csv     : where the PAM map puts the target cloud (error, mm)
  M3_seizure_detectors.json : per-seizure sensitivity / latency / false pauses of each EEG detector

Controller rules (stray-bubble fixes from A09 kept: compare only once the target cloud is seen; hold, no back-off):
  R1 PAM map every 5 pulses. Flag if the energy outside tumour+5 mm (vs target) is above a threshold set at the
     99.9th percentile of stray-free maps (Gaussian fit to the k-Wave null distribution). STOP after 2 flags in a row.
  R2 Every map also gives the cloud position. If the cloud centre is > 5 mm from the planned spot on 2 maps in a row
     (head moved / focus slipped), STOP and re-register.
  R3 EEG seizure detector (M3); PAUSE 60 s on alarm.
  R4 skull temperature (A08 lumped model) is handled by the thermal agent; not repeated here.

Event model (ASSUMPTIONS, each swept or labelled):
  P_STRAY   = 0.15 per session a stray cavitation cloud appears (as A09); time uniform in the session
  L_STRAY   ~ uniform(-15, 0) dB emission vs target cloud (a cloud that can damage tissue is a real cloud;
              quieter single-bubble events are assumed not to damage tissue)
  P_SLIP    = 0.05 per session the focus/head shifts by 3-15 mm (uniform), time uniform
  N_DMG     = 50 pulses at the same off-target place before tissue damage starts (assumption; histotripsy lesions
              build up over tens to hundreds of pulses, Wang et al. 2009). Swept 10-200.
  PRF       = 420 pulses/s total (A08: 19,239 spots x 10 pulses in 7.6 min); session = 20 min.
"""
import json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
N_SESS = 2000
PRF = 420.0
SESS_S = 20 * 60
MAP_PULSES = 5
N_MAPS = int(SESS_S * PRF / MAP_PULSES)
P_STRAY = 0.15
P_SLIP = 0.05
MARGIN = 5.0

M1 = json.load(open(HERE / "M1_detection_stats.json"))
loc = list(csv.DictReader(open(HERE / "M1_localisation.csv")))
M3 = json.load(open(HERE / "M3_seizure_detectors.json"))


def model_dists(m):
    null = np.array(M1[m]["none"])
    mu, sd = null.mean(), null.std(ddof=1)
    thr = mu + 3.09 * sd                       # 99.9th percentile of the Gaussian fit
    levels = sorted(int(k) for k in M1[m] if k != "none")
    pos = {L: np.array(M1[m][str(L)]) for L in levels}
    return mu, sd, thr, levels, pos


def simulate(model, n_dmg=50, n_sess=N_SESS, seed=0, l_min=-15.0):
    r = np.random.default_rng(seed)
    mu, sd, thr, levels, pos = model_dists(model)
    from math import erf
    p_fa = 1 - 0.5 * (1 + erf((thr - mu) / sd / np.sqrt(2)))
    # localisation error of the cloud (target sources, this model)
    errs = np.array([float(x["error_mm"]) for x in loc if x["model"] == model and x["kind"] == "target"])
    out = []
    for s in range(n_sess):
        stray_t = r.uniform(0, SESS_S) if r.random() < P_STRAY else None
        slip_t = r.uniform(0, SESS_S) if r.random() < P_SLIP else None
        slip_d = r.uniform(3, 15)
        stop_t = None; reason = None
        # --- false stops from stray-free maps: P(2 flags in a row) per map ~ p_fa^2
        n_pairs = N_MAPS - 1
        t_fs = None
        k_first = r.geometric(p_fa ** 2) if p_fa > 0 else np.inf
        if k_first < n_pairs:
            t_fs = k_first * MAP_PULSES / PRF
        # --- false re-registration stops: cloud measured > margin away when it is not (localisation error tail)
        # each map's error drawn from the k-Wave error set + 0.5 mm jitter; P(err>margin) per map
        p_loc_fa = np.mean(errs + 0.5 > MARGIN) if len(errs) else 0
        t_lf = None
        if p_loc_fa > 0:
            k = r.geometric(p_loc_fa ** 2)
            if k < n_pairs:
                t_lf = k * MAP_PULSES / PRF
        # a false flag pair costs a ~1 s pause + re-map, it does NOT end the session (counted, not acted on here)
        n_false = int(t_fs is not None) + int(t_lf is not None)
        cands = []
        dmg = False; caught_pulses = None; caught_kind = None
        # --- stray cloud: maps after onset; each map's statistic drawn from the k-Wave distribution at that loudness
        if stray_t is not None:
            L = r.uniform(l_min, 0)
            Lk = min(levels, key=lambda x: abs(x - L))
            st = r.choice(pos[Lk], size=4000)
            fl = st > thr
            both = np.nonzero(fl[1:] & fl[:-1])[0]
            k = both[0] + 2 if len(both) else np.inf          # maps until stop
            cands.append((stray_t + k * MAP_PULSES / PRF if np.isfinite(k) else None, "stray caught"))
            pulses_at_stray = k * MAP_PULSES if np.isfinite(k) else np.inf
        if slip_t is not None:
            # measured cloud position = true displaced position + localisation error; flagged if > margin
            meas = slip_d + r.choice(errs, size=4000) * r.choice([-1, 1], size=4000) if len(errs) else np.full(4000, slip_d)
            fl = meas > MARGIN
            both = np.nonzero(fl[1:] & fl[:-1])[0]
            k = both[0] + 2 if len(both) else np.inf
            cands.append((slip_t + k * MAP_PULSES / PRF if np.isfinite(k) else None, "slip caught"))
        cands = [c for c in cands if c[0] is not None and c[0] < SESS_S]
        if cands:
            stop_t, reason = min(cands)
        # damage: an off-target event got >= n_dmg pulses before the session stopped
        if stray_t is not None and (stop_t is None or stop_t > stray_t):
            n_p = (min(stop_t, SESS_S) - stray_t) * PRF if stop_t is not None else (SESS_S - stray_t) * PRF
            dmg |= n_p >= n_dmg
        if slip_t is not None and slip_d > MARGIN and (stop_t is None or stop_t > slip_t):
            n_p = ((stop_t if stop_t is not None else SESS_S) - slip_t) * PRF   # conservative: every pulse after the
            dmg |= n_p >= n_dmg                                              # slip lands in the same wrong place
        out.append(dict(n_false=n_false, stray=stray_t is not None, slip=slip_t is not None and slip_d > MARGIN, stop=reason,
                        damage=bool(dmg), stop_t=stop_t))
    return out, thr, p_fa


def summarise(out):
    n = len(out)
    d = sum(o["damage"] for o in out)
    fs = sum(o["n_false"] for o in out)
    st = [o for o in out if o["stray"]]
    sc = sum(o["stop"] == "stray caught" for o in st)
    # 95 % upper bound (rule of three if zero)
    ub = 3 / n if d == 0 else (d + 1.96 * np.sqrt(d)) / n
    return dict(sessions=n, damage_sessions=d, p_damage=d / n, p_damage_95ub=ub, false_stops=fs,
                strays=len(st), strays_caught=sc)


rows = []
for l_min in (-15.0, -6.0):
    for model in ("naive", "corrected_err", "corrected"):
        for n_dmg in (10, 20, 50, 100, 200):
            out, thr, p_fa = simulate(model, n_dmg, seed=n_dmg, l_min=l_min)
            s = summarise(out)
            rows.append(dict(model=model, stray_loudness_min_dB=l_min, n_dmg_pulses=n_dmg, threshold_dB=round(thr, 2),
                             p_false_flag_per_map=p_fa, **s))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
# no monitoring at all: every stray / slip runs to the end of the session
nm = dict(model="no_monitoring", n_dmg_pulses=50, sessions=N_SESS,
          p_damage=P_STRAY + P_SLIP * (15 - MARGIN) / 12 - P_STRAY * P_SLIP * (15 - MARGIN) / 12)
rows.append(nm)
# seizure part (from M3)
for r_ in M3["rows"]:
    rows.append(dict(model="EEG_" + r_["detector"], description=r_["description"], seizure_sensitivity=r_["sensitivity"],
                     median_latency_s=r_["median_latency_s"], false_pauses_per_20min=r_["false_pauses_per_20min_session"]))
keys = []
for r_ in rows:
    keys += [k for k in r_ if k not in keys]
with open(HERE / "M4_offtarget_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

plt.rcParams.update({"font.size": 13})
fig, axs = plt.subplots(1, 2, figsize=(15, 5.8))
cols = {"naive": "#c9563c", "corrected_err": "#e0a03a", "corrected": "#2f7bbf"}
lbl = {"naive": "naive PAM (water)", "corrected_err": "skull-corrected, imperfect model", "corrected": "skull-corrected"}
for m in cols:
    for lm, ls in ((-15.0, "-"), (-6.0, "--")):
        rr = [r_ for r_ in rows if r_.get("model") == m and r_.get("stray_loudness_min_dB") == lm]
        axs[0].semilogy([r_["n_dmg_pulses"] for r_ in rr], [max(r_["p_damage"], 1e-4) for r_ in rr], "o" + ls, color=cols[m], lw=2.2,
                        label=f"{lbl[m]}, strays {lm:.0f} to 0 dB")
axs[0].axhline(nm["p_damage"], color="k", ls="--"); axs[0].text(12, nm["p_damage"] * 1.15, "no monitoring", fontsize=11)
axs[0].set_xscale("log"); axs[0].set_xlabel("pulses at one off-target spot before damage starts (assumption)")
axs[0].set_ylabel("chance of any off-target damage per session")
axs[0].set_title("Off-target damage per 20-min session\n(solid: strays -15..0 dB; dashed: -6..0 dB; 1e-4 = none seen)"); axs[0].legend(fontsize=8)
e = [r_ for r_ in M3["rows"]]
x = np.arange(len(e))
axs[1].bar(x - 0.2, [r_["sensitivity"] * 100 for r_ in e], 0.4, color="#2f7bbf", label="seizures caught (%)")
ax2 = axs[1].twinx()
ax2.bar(x + 0.2, [r_["false_pauses_per_hour"] for r_ in e], 0.4, color="#c9563c", label="false pauses per hour")
axs[1].set_xticks(x); axs[1].set_xticklabels([r_["detector"] for r_ in e]); axs[1].set_ylabel("seizures caught (%)", color="#2f7bbf")
ax2.set_ylabel("false pauses per hour", color="#c9563c")
for i, r_ in enumerate(e):
    axs[1].text(i - 0.2, r_["sensitivity"] * 100 + 1, f"{r_['sensitivity']*100:.0f}%\n{r_['median_latency_s']:.1f}s", ha="center", fontsize=10)
axs[1].set_ylim(0, 115)
axs[1].set_title("EEG seizure detectors on 2000 test sessions\n(D0 = old A09 rule; label: caught %, median delay)")
fig.tight_layout(); fig.savefig(HERE / "figures" / "M4_controller_stats.png", dpi=200); plt.close(fig)
