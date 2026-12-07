"""
N3d: (1) latency budgets for every closed loop, measured from the N3a-N3c simulations plus
hardware assumptions; (2) skull-heating / duty savings of closed loop vs open loop;
(3) scenario 5: biomarker-triggered LIFU for depression / OCD (Scangos 2021-style), and
(4) one combined CSV summary for N3.

Scenario 5 model: a symptom state ("biomarker high") switches on and off as a 2-state Markov
process (mean episode 3 min, 20% of the time; ASSUMPTION). Scangos et al. 2021 (Nat Med) used an
amygdala gamma biomarker and delivered 6 s of VC/VS stimulation per detection. The helmet cannot
see amygdala gamma; it gets a scalp EEG proxy (e.g. frontal theta/alpha features) whose
detection quality is only known as an AUC. Scores are Gaussian with d' = sqrt(2)*Phi^-1(AUC),
updated every 2 s. Compared: continuous, fixed 25% duty, closed loop for AUC 0.65/0.75/0.85 and
an implant-like 0.95. Outputs: fraction of symptom-state time treated, fraction of stimulation
that lands in the symptom state, ON time per hour, skull heating.

Run: python N3d_budget_thermal_mood.py   (~2 min; needs N3a/N3b/N3c results in results/)
"""
import csv
import time
import numpy as np
from scipy.stats import norm
from scipy.signal import butter, sosfilt, group_delay, sos2tf
import n3_common as N

plt = N.style()


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pd_detection_delay():
    """Re-run a 120 s PD sim to measure true-burst-onset -> stim ON delay for LFP and EEG control."""
    import N3a_parkinson_beta as P
    from scipy.signal import coherence
    ou, inp, cb, pink = P.make_noise(11, 80.0)
    cal = P.simulate(80.0, 11, ["off"], 0.0, 0.0)
    S0 = cal["S"][0]
    from scipy.signal import sosfilt as sf
    sos_b = butter(3, [13, 30], "bandpass", fs=P.FS, output="sos")
    sb = sf(sos_b, S0); lag = int(0.02 / P.DT); sb_l = np.concatenate([np.zeros(lag), sb[:-lag]])
    # g for coherence 0.2 (same mapping as N3a: g ~ 1.08)
    g = 1.08
    e = g * sb_l / 8.0 + cb + 0.7 * pink
    det = P.Detector(1); ee = [det.step(e[None, j * P.BLOCK:(j + 1) * P.BLOCK])[0] for j in range(len(e) // P.BLOCK)]
    thr_e = np.percentile(np.array(ee)[500:], 75)
    thr_l = np.percentile(cal["env_l"][0, 500:], 75)
    i0 = int(5 / P.DT)
    thr_true = np.percentile(P.beta_env_true(S0[i0:]), 75)
    r = P.simulate(120.0, 404, ["alfp", "aeeg"], 0.0, g, thr_l, thr_e)   # delta 0: measure detection only
    env = P.beta_env_true(r["S"][0])
    st, en, dur = P.bursts(env, thr_true)
    out = {}
    for j, nm in enumerate(["LFP", "EEG"]):
        u = r["u"][j]
        d = []; hit = 0; nl = 0
        for s_, e_, du in zip(st, en, dur):
            if du < 0.4 or s_ * P.DT < 5:
                continue
            nl += 1
            b0, b1 = s_ // P.BLOCK, e_ // P.BLOCK
            on = np.where(u[b0:b1 + 1] > 0)[0]
            if len(on):
                hit += 1; d.append(on[0] * P.BLOCK * P.DT * 1e3)
        out[nm] = (np.median(d) if d else np.nan, hit / max(nl, 1), nl)
    return out


def artifact_latch(T=120.0, seed=21):
    """Does the helmet's own artifact keep an amplitude-triggered (beta) loop switched ON?
    EEG proxy from N3a (1 a.u. ~ 4 uV of cortical beta, ASSUMPTION). While ON the helmet pulses at
    PRF 1 kHz / 36% duty. Residual after each mitigation comes from N3c's 20 kHz chain."""
    import N3a_parkinson_beta as P
    import N3c_phase_artifact as C
    from scipy.signal import lfilter as lf
    t1, K = C.kernels(500)
    i0 = int(np.argmin(np.abs(t1)))
    seg = slice(i0 + 100, i0 + 450)
    elec_ratio = np.abs(K[("elec", True)][seg]).mean() / np.abs(K[("elec", False)][seg]).mean()
    step_e = np.abs(K[("elec", False)][seg]).mean()   # uV step while ON at 1 mV pickup
    mech = 50.0
    res = {"clean": (0, 0), "M0 none": (1, 1), "M2 blanking": (elec_ratio, 1), "M3 template": (0.1, 0.2), "M4 blank+template": (elec_ratio * 0.1, 0.2)}
    ou, inp, cb, pink = P.make_noise(seed, T)
    n = len(cb); base = cb + 0.7 * pink          # cortical beta + pink, no STN coupling needed here
    det = P.Detector(1)
    cal = [det.step(base[None, j * P.BLOCK:(j + 1) * P.BLOCK])[0] for j in range(int(30 / P.DT) // P.BLOCK)]
    thr = np.percentile(np.array(cal)[100:], 75)
    out = {}
    a_m = np.exp(-P.DT / 0.03); a_e = np.exp(-P.DT / 0.002)
    rng = np.random.default_rng(seed)
    for name, (fe, fm) in res.items():
        det = P.Detector(1); on = False; since = 0; u = np.zeros(n); xe = 0.0; xm = 0.0
        eeg = base.copy(); onf = []
        ge = rng.normal(1, 0.1); gm = rng.normal(1, 0.2)
        for j in range(n // P.BLOCK):
            sl = slice(j * P.BLOCK, (j + 1) * P.BLOCK)
            # artifact for this block from the current ON state (uV -> a.u. at 4 uV per a.u.)
            ue = np.full(P.BLOCK, float(on))
            ye = lf([1 - a_e], [1, -a_e], ue * step_e * fe * ge, zi=[xe * a_e])[0]; xe = ye[-1]
            ym = lf([1 - a_m], [1, -a_m], ue * mech * fm * gm, zi=[xm * a_m])[0]; xm = ym[-1]
            if name in ("M3 template", "M4 blank+template"):
                pass
            eeg[sl] = base[sl] + (ye + ym) / 4.0
            env = det.step(eeg[None, sl])[0]
            t = j * P.BLOCK * P.DT
            if env > thr:
                if not on:
                    since = t
                on = True
            elif on and t - since >= P.MIN_ON_S:
                on = False
            u[sl] = on
        out[name] = u[int(10 / P.DT):].mean()
    return out, elec_ratio


def mood_model(rng, hours=200.0, dt=2.0):
    n = int(hours * 3600 / dt)
    p_on = dt / (180.0 * 4)   # mean OFF episode 12 min -> 20% ON with 3 min ON episodes
    p_off = dt / 180.0
    s = np.zeros(n, bool); st = False
    r = rng.random(n)
    for i in range(n):
        st = (r[i] >= p_off) if st else (r[i] < p_on)
        s[i] = st
    rows = []
    traces = {}
    for name, auc in (("Closed loop, EEG proxy AUC 0.65", 0.65), ("Closed loop, EEG proxy AUC 0.75", 0.75),
                      ("Closed loop, EEG proxy AUC 0.85", 0.85), ("Closed loop, implant-like AUC 0.95", 0.95)):
        dp = np.sqrt(2) * norm.ppf(auc)
        z = rng.normal(0, 1, n) + dp * s
        # smooth over 3 updates (6 s)
        zs = np.convolve(z, np.ones(3) / 3, "full")[:n]
        thr = np.percentile(zs, 88)   # budget: about as much ON time as the symptom state lasts
        on = np.zeros(n, bool); k = 0
        while k < n:
            if zs[k] > thr:
                on[k:k + 3] = True; k += 3          # 6 s burst (Scangos 2021), then re-check
            else:
                k += 1
        traces[name] = on
    traces["Continuous"] = np.ones(n, bool)
    sched = np.zeros(n, bool)
    per = int(240 / dt); sched[(np.arange(n) % per) < per // 4] = True
    traces["Fixed 25% schedule"] = sched
    for name, on in traces.items():
        T = N.skull_temp_fast(on.astype(float), dt, 3.0)
        hp = T[: (len(T) // 1800) * 1800].reshape(-1, 1800).max(1)    # peak within each hour
        rows.append(dict(scenario="Depression/OCD biomarker", mode=name,
                         symptom_time_treated_pct=round(100 * (on & s).sum() / s.sum(), 1),
                         stim_in_symptom_state_pct=round(100 * (on & s).sum() / max(on.sum(), 1), 1),
                         on_min_per_hour=round(60 * on.mean(), 1), peak_skull_dT_C=round(float(np.median(hp)), 2), worst_hour_peak_dT_C=round(T.max(), 2)))
    return rows, s, traces


def main():
    t0 = time.time()
    rows_all = []
    # ---------------- PD summary rows
    pd = read(N.RES / "N3a_pd_summary.csv")
    for r in pd:
        if r["delta"] == "0.06":
            rows_all.append(dict(scenario="1 Parkinson beta", condition=r["mode"], metric="time in long bursts (%)", value=r["long_burst_time_pct"],
                                 change_vs_no_stim_pct=r["long_burst_change_pct"], stim_on_pct=r["stim_on_pct"], peak_skull_dT_C=r["peak_skull_dT_C"]))
    latch, er = artifact_latch()
    print("artifact latch test (ON fraction of an amplitude-triggered beta loop)", latch, "blanking leaves", er)
    for k, v in latch.items():
        rows_all.append(dict(scenario="4 US artifact", condition=f"beta-triggered loop, {k}", metric="ON fraction (no real bursts change)", value=round(v, 3)))
    N.write_csv(N.RES / "N3d_artifact_latch.csv", [dict(mitigation=k, on_fraction=round(v, 3)) for k, v in latch.items()])
    delays = pd_detection_delay()
    print("PD burst-onset -> stim delay", delays)

    # ---------------- epilepsy rows
    ep = read(N.RES / "N3b_detector_summary.csv")
    for r in ep:
        rows_all.append(dict(scenario="2 Epilepsy detection", condition=f"{r['detector']} | {r['dataset']}", metric="sensitivity",
                             value=r["sensitivity"], fa_per_h=r["fa_per_h"], latency_s=r["median_latency_s"]))
    rs = read(N.RES / "N3b_responsive_stim.csv")
    for r in rs:
        rows_all.append(dict(scenario="2 Epilepsy responsive stim", condition=f"{r['detector']}, abort p={r['p_abort_per_burst']}",
                             metric="seizure time removed (%)", value=r["mean_seizure_time_cut_pct"], stim_on_s_per_seizure=r["mean_on_s_per_seizure"]))
    ep_lat = {r["detector"]: r["median_latency_s"] for r in ep if r["dataset"].startswith("Jansen")}

    # ---------------- phase rows
    ph = read(N.RES / "N3c_phase_summary.csv")
    for r in ph:
        rows_all.append(dict(scenario="3 Phase-locked", condition=f"{r['rhythm']}, refr {r['refractory_s']} s, SNR {r['snr']}, {r['mitigation']}, {r['method']}",
                             metric="circular SD of phase error (deg)", value=r["circ_sd_deg"], mean_err_deg=r["mean_err_deg"], within_45_pct=r["within_45deg_pct"]))
    art = read(N.RES / "N3c_artifact_residual.csv")
    for r in art:
        if r["band"] in ("alpha", "beta"):
            rows_all.append(dict(scenario="4 US artifact", condition=f"train {r['train_ms']} ms, pickup {float(r['elec_pickup_uV']) / 1e3:g} mV, {r['mitigation']}, {r['band']} band",
                                 metric="residual artifact (uV RMS)", value=r["residual_rms_uV"]))

    # ---------------- mood model
    rng = np.random.default_rng(5)
    mood, s, traces = mood_model(rng)
    for r in mood:
        print(r)
        rows_all.append(dict(scenario="5 Depression/OCD biomarker", condition=r["mode"], metric="symptom-state time treated (%)",
                             value=r["symptom_time_treated_pct"], stim_in_symptom_pct=r["stim_in_symptom_state_pct"],
                             stim_on_pct=round(100 * r["on_min_per_hour"] / 60, 1), peak_skull_dT_C=r["peak_skull_dT_C"]))
    N.write_csv(N.RES / "N3d_mood_biomarker.csv", mood)

    # ---------------- latency budget
    sos = butter(3, [13, 30], "bandpass", fs=2000, output="sos")
    b, a = sos2tf(sos)
    hw = dict(ADC=N.ADC_BLOCK_MS, transfer=N.TRANSFER_MS, compute=N.COMPUTE_MS, steer=N.STEER_TABLE_MS, acoustic=N.ACOUSTIC_TOF_MS)
    mf_lat = float(ep_lat.get("Multi-feature + boosted trees", "nan") or "nan")
    budgets = [
        ("PD beta, EEG proxy", dict(hw, **{"detect (filter+smooth+threshold)": delays["EEG"][0]})),
        ("PD beta, implant LFP", dict(hw, **{"detect (filter+smooth+threshold)": delays["LFP"][0]})),
        ("Seizure (multi-feature)", dict(hw, **{"detect (2 s windows, 3 in a row)": mf_lat * 1e3})),
        ("Alpha phase (10 Hz)", dict(hw)),
        ("Slow-wave phase", dict(hw)),
    ]
    brows = []
    for name, parts in budgets:
        tot = sum(v for v in parts.values() if np.isfinite(v))
        brows.append(dict(scenario="latency budget", loop=name, total_ms=round(tot, 2), **{k: round(v, 3) for k, v in parts.items()}))
    brows.append(dict(scenario="latency budget", loop="(only if target is outside the +-5 mm steering block) stage move", total_ms=N.STAGE_MOVE_MS))
    N.write_csv(N.RES / "N3d_latency_budget.csv", brows)
    for r in brows:
        print(r)
        rows_all.append(dict(scenario="Latency budget", condition=r["loop"], metric="detect->steer->fire total (ms)", value=r["total_ms"]))
    rows_all.append(dict(scenario="Latency budget", condition="PD burst catch rate (bursts > 400 ms that got stimulation)", metric="fraction",
                         value=f"LFP {delays['LFP'][1]:.2f} / EEG {delays['EEG'][1]:.2f}"))

    fig, ax = plt.subplots(figsize=(11, 4.2))
    cols = {"ADC": "#9aa5b1", "transfer": "#c4ccd4", "compute": N.C_RAND, "steer": N.C_ADAPT, "acoustic": N.C_EEG}
    names = [b_[0] for b_ in budgets]
    for i, (name, parts) in enumerate(budgets):
        left = 0
        for k, v in parts.items():
            if not np.isfinite(v):
                continue
            c = cols.get(k, N.C_CONT)
            ax.barh(i, v, left=left, color=c, label=k if i == 0 or k.startswith("detect") and i in (0, 2) else None, edgecolor="white", lw=0.5)
            left += v
        ax.text(left * 1.05, i, f"{left:.0f} ms" if left > 20 else f"{left:.1f} ms", va="center", fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(1, 8000); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("time from brain event to ultrasound at the target (ms, log scale)")
    ax.axvline(N.STAGE_MOVE_MS, color="k", ls=":", lw=0.8); ax.text(N.STAGE_MOVE_MS * 1.05, 4.3, "stage move\n(avoid: park first)", fontsize=8)
    h, l = ax.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), fontsize=8, loc="lower right")
    ax.set_title("Closed-loop latency budget: hardware ~7 ms (phase loops predict ahead to cancel it); detection dominates")
    fig.tight_layout(); fig.savefig(N.FIG / "N3d_latency_budget.png"); plt.close(fig)

    # ---------------- thermal figure: continuous vs closed loop and allowed intensity
    pdr = {r["mode"]: r for r in pd if r["delta"] == "0.06"}
    labels = ["PD: continuous", "PD: adaptive EEG", "Seizure: responsive", "Mood: continuous", "Mood: closed loop AUC 0.75"]
    on_frac = [1.0, float(pdr["Adaptive (EEG proxy)"]["stim_on_pct"]) / 100,
               None, 1.0, next(r["peak_skull_dT_C"] for r in mood if "0.75" in r["mode"]) / 3.0]
    # NOTE: mood uses the typical hourly PEAK heating / 3 C (bursts cluster inside 3-min symptom episodes,
    # so the peak, not the mean ON time, sets the limit). PD uses mean ON (epochs ~0.3 s << 90 s).
    # seizure: ON s per seizure / (1 seizure per day of 1 h helmet session) -> tiny; include false alarms
    mf = next(r for r in rs if r["detector"] == "Multi-feature + boosted trees" and r["p_abort_per_burst"] == "0.4")
    on_frac[2] = (float(mf["mean_on_s_per_seizure"]) + float(mf["false_alarm_on_s_per_h"])) / 3600
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2))
    dts = 1.0; t = np.arange(0, 1800, dts)
    rng2 = np.random.default_rng(1)
    for lab, f, c in (("continuous", 1.0, N.C_CONT), (f"adaptive, {100 * on_frac[1]:.0f}% ON", on_frac[1], N.C_ADAPT)):
        # random ON/OFF with that duty, ~0.3 s epochs, simulated at 0.1 s
        tt = np.arange(0, 1800, 0.1)
        u = (rng2.random(len(tt)) < f).astype(float) if f < 1 else np.ones(len(tt))
        T = N.skull_temp_fast(u, 0.1, 3.0)
        axs[0].plot(tt / 60, T, color=c, label=lab)
    axs[0].axhline(2.0, color="k", ls=":"); axs[0].text(1, 2.05, "2 C limit (ITRUSST)", fontsize=8)
    axs[0].set_xlabel("time (min)"); axs[0].set_ylabel("skull temperature rise (C)"); axs[0].legend(fontsize=9)
    axs[0].set_title("Skull heating, same pulse settings\n(lumped model, 90 s time constant; 3 C if always ON, assumed)")
    for k_, dTc in enumerate((1.5, 3.0, 6.0)):
        allowed = [min(1.0 / max(f, 1e-6) * 2.0 / dTc, 50) for f in on_frac]
        axs[1].bar(np.arange(5) + (k_ - 1) * 0.27, allowed, 0.27, label=f"always-ON rise {dTc} C", color=[N.C_ADAPT, N.C_EEG, N.C_CONT][k_], alpha=0.85)
    axs[1].axhline(1.0, color="k", lw=0.8)
    axs[1].set_yscale("log"); axs[1].set_xticks(range(5)); axs[1].set_xticklabels(labels, rotation=20, fontsize=8.5)
    axs[1].set_ylabel("allowed intensity vs. planned\n(x, capped at 50)"); axs[1].legend(fontsize=8)
    axs[1].set_title("Heat headroom: how much stronger each loop\ncould pulse and stay under 2 C")
    fig.tight_layout(); fig.savefig(N.FIG / "N3d_thermal_headroom.png"); plt.close(fig)
    for lab, f in zip(labels, on_frac):
        rows_all.append(dict(scenario="Thermal", condition=lab, metric="effective heating fraction (peak-based for mood)", value=round(f, 4),
                             peak_skull_dT_C=round(3.0 * f, 2)))

    # ---------------- mood figure
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    sl = slice(0, int(3600 / 2))
    tt = np.arange(sl.stop) * 2 / 60
    axs[0].fill_between(tt, 0, s[sl] * 1.0, step="post", color=N.C_CONT, alpha=0.25, label="symptom state (biomarker high)")
    for k_, (nm, c) in enumerate((("Closed loop, EEG proxy AUC 0.75", N.C_EEG), ("Closed loop, implant-like AUC 0.95", N.C_ADAPT))):
        axs[0].fill_between(tt, 1.1 + 0.5 * k_, 1.1 + 0.5 * k_ + 0.4 * traces[nm][sl], step="post", color=c, label=nm.replace("Closed loop, ", "stim: "))
    axs[0].set_yticks([]); axs[0].set_xlabel("time (min)"); axs[0].legend(fontsize=8, loc="upper right", ncol=1)
    axs[0].set_ylim(0, 2.6); axs[0].set_title("Biomarker-triggered 6 s LIFU bursts (first hour)")
    m_ = mood
    x = np.arange(len(m_))
    axs[1].bar(x - 0.2, [r["symptom_time_treated_pct"] for r in m_], 0.4, color=N.C_ADAPT, label="symptom time treated (%)")
    axs[1].bar(x + 0.2, [r["on_min_per_hour"] / 60 * 100 for r in m_], 0.4, color=N.C_CONT, label="helmet ON time (%)")
    axs[1].set_xticks(x); axs[1].set_xticklabels([r["mode"].replace("Closed loop, ", "").replace("EEG proxy ", "EEG ").replace("implant-like ", "implant ") for r in m_], rotation=25, fontsize=8)
    axs[1].legend(fontsize=8); axs[1].set_title("Treat the symptom state, not the whole hour")
    fig.tight_layout(); fig.savefig(N.FIG / "N3d_mood_biomarker.png"); plt.close(fig)

    N.write_csv(N.RES / "N3_summary.csv", rows_all)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
