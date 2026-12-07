"""
Monitor M3: a better seizure detector for the helmet's safety controller.

The A09 controller used one rule: 1 s line length > 2x baseline. On its own toy EEG it caught 72 % of seizures.
Here the test is made HARDER and more realistic, and four detectors are compared on the same data:

Synthetic 8-channel EEG at 500 Hz (all amplitudes are assumptions in typical scalp-EEG ranges):
  background : 1/f ("pink") noise 15-30 uV + intermittent 10 Hz alpha
  artifacts  : eye blinks (frontal, 80-200 uV), chewing/EMG bursts (20-120 Hz, 20-60 uV),
               electrode pops (DC step + 0.5 s recovery), slow movement drift,
               THERAPY PULSES: 200 Hz pick-up spikes (50-400 uV, random gain drift) gated in
               spot-to-spot bursts (on ~0.25-0.6 s, off 30-80 ms), which also give a few-Hz envelope;
               gain changes when the drive ramps.
  seizures   : three types, random amplitude, ramp-up 2-10 s, focal (strongest on 1-3 channels near the tumour):
               (a) 3 Hz spike-and-wave 60-250 uV
               (b) evolving rhythmic discharge 9 -> 4 Hz, 30-150 uV
               (c) low-voltage fast activity 15-30 Hz, 15-50 uV, evolving into (b)
Detectors (1 s windows, 0.5 s hop):
  D0  line length > 2x baseline on 1 channel (A09)
  D1  line length > k x baseline, any channel, after artifact cleaning
  D2  combined rule: z-scored line length + nonlinear (Teager) energy + 3-30 Hz power + rhythmicity, 2-of-3 windows
  D3  small classifier (gradient-boosted trees, 24 features x channel-max), trained on SEPARATE sessions
Cleaning (D1-D3): the controller KNOWS when it fires, so the pulse samples are blanked and interpolated and the
known burst-envelope is regressed out (like gradient-artifact subtraction in EEG-fMRI, Allen et al. 2000).

Metrics over 2000 test sessions of 5 min (167 h): per-seizure sensitivity, detection latency, false pauses per hour.
"""
import time, json
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
FS = 500
NCH = 8
SESS_S = 180
WIN = FS; HOP = FS // 2
P_SEIZ = 0.3                 # per test session (raised from 0.05 so >500 seizures are tested)


def pink(rng, n, nch):
    w = rng.normal(0, 1, (nch, n))
    W = np.fft.rfft(w, axis=1); f = np.fft.rfftfreq(n, 1 / FS); f[0] = 1
    W /= np.sqrt(f)[None]; W[:, f < 0.5] *= 0.2
    x = np.fft.irfft(W, n, axis=1)
    return x / x.std(1, keepdims=True)


def make_session(rng, seizure=None, therapy=True):
    n = SESS_S * FS; t = np.arange(n) / FS
    amp = rng.uniform(15, 30)
    x = pink(rng, n, NCH) * amp
    # alpha bursts
    a_env = (np.convolve(rng.random(n) < 0.0008, np.ones(FS * 2), "same") > 0).astype(float)
    a_env = np.convolve(a_env, np.hanning(FS) / np.hanning(FS).sum(), "same")
    x += (rng.uniform(5, 20) * a_env * np.sin(2 * np.pi * rng.uniform(9, 11) * t))[None] * rng.uniform(0.3, 1, (NCH, 1))
    art = np.zeros((NCH, n))
    # blinks (frontal channels 0,1)
    for tb in np.nonzero(rng.random(n) < 0.15 / FS)[0]:
        L = int(0.35 * FS); seg = rng.uniform(80, 200) * np.hanning(L)
        e = min(n, tb + L); art[:2, tb:e] += seg[:e - tb] * np.array([[1.0], [0.8]])
    # EMG / chewing bursts
    for tb in np.nonzero(rng.random(n) < 0.03 / FS)[0]:
        L = int(rng.uniform(0.5, 3) * FS); e = min(n, tb + L)
        b, a = signal.butter(4, [20, 120], "bandpass", fs=FS)
        emg = signal.lfilter(b, a, rng.normal(0, 1, (NCH, e - tb)), axis=1)
        art[:, tb:e] += rng.uniform(20, 60) * emg / emg.std() * rng.uniform(0.2, 1, (NCH, 1))
    # electrode pops
    for tb in np.nonzero(rng.random(n) < 0.01 / FS)[0]:
        ch = rng.integers(NCH); L = n - tb
        art[ch, tb:] += rng.uniform(100, 400) * np.exp(-np.arange(L) / (0.5 * FS)) * rng.choice([-1, 1])
    # slow drift
    art += np.cumsum(rng.normal(0, 0.3, (NCH, n)), 1)
    art -= np.linspace(art[:, 0], art[:, -1], n, axis=1)
    ref = np.zeros(n)
    pulses = np.zeros(n, bool)
    if therapy:
        # gated therapy: bursts of 200 Hz pulses on spot, short gaps when steering to the next spot
        k = 0; on = True; t0 = int(rng.uniform(4.6, 6) * FS)
        k = t0
        while k < n:
            L = int(rng.uniform(0.25, 0.6) * FS) if on else int(rng.uniform(0.03, 0.08) * FS)
            if on:
                idx = np.arange(k, min(n, k + L), FS / 200.0).astype(int)
                pulses[idx] = True
                ref[k:min(n, k + L)] = 1.0
            k += L; on = not on
        gain = np.exp(np.cumsum(rng.normal(0, 0.002, n)))
        chg = rng.uniform(0.3, 1.0, (NCH, 1))
        A = rng.uniform(50, 400)
        spk = np.zeros(n); spk[pulses] = A * gain[pulses] * rng.uniform(0.8, 1.2, pulses.sum())
        # pulse artifact: 2-sample spike + small ringing tail
        ker = np.array([1.0, 0.5, -0.2, -0.1])
        spk = np.convolve(spk, ker)[:n]
        art += chg * spk[None]
        # rectified envelope (DC offset while on) - the few-Hz gating artifact
        envA = rng.uniform(10, 60)
        b, a = signal.butter(2, 30, fs=FS)
        art += chg * envA * signal.lfilter(b, a, ref * gain)[None]
    x += art
    lab = np.zeros(n, bool)
    info = None
    if seizure is not None:
        ts, dur, kind = seizure
        i0 = int(ts * FS); i1 = min(n, int((ts + dur) * FS)); tt = np.arange(i1 - i0) / FS
        ramp = 1 - np.exp(-3 * tt / rng.uniform(2, 10))      # reaches ~95 % in 2-10 s
        if kind == "spike_wave":
            A = rng.uniform(60, 250); f = rng.uniform(2.5, 3.5)
            ph = 2 * np.pi * f * tt
            s = A * (0.6 * np.exp(-((np.mod(ph, 2 * np.pi) - 0.3) / 0.25) ** 2) * -2 + 0.8 * np.sin(ph - 0.5))
        elif kind == "rhythmic":
            A = rng.uniform(30, 150); f = 9 - 5 * tt / tt[-1]
            s = A * np.sin(2 * np.pi * np.cumsum(f) / FS) * (1 + 0.3 * np.sin(2 * np.pi * 0.3 * tt))
        else:
            A = rng.uniform(15, 50); f = np.where(tt < tt[-1] * 0.4, rng.uniform(15, 30), 6.0)
            s = A * np.sin(2 * np.pi * np.cumsum(f) / FS) * np.where(tt < tt[-1] * 0.4, 1, 2.5)
        focal = rng.integers(NCH)
        w = np.exp(-np.abs(np.arange(NCH) - focal) / rng.uniform(0.7, 2.5))
        x[:, i0:i1] += w[:, None] * (s * ramp)[None]
        lab[i0:i1] = True
    return x.astype(np.float32), pulses, ref, lab


# ------------------------------------------------------------------ cleaning
def clean(x, pulses, ref):
    y = x.astype(np.float64).copy()
    # 1) blank +-1 sample around each known pulse and linearly interpolate (controller knows its own pulse times)
    bad = pulses.copy(); bad[1:] |= pulses[:-1]; bad[2:] |= pulses[:-2]
    good = ~bad
    idx = np.arange(len(bad))
    for c in range(y.shape[0]):
        y[c, bad] = np.interp(idx[bad], idx[good], y[c, good])
    # 2) regress out the known burst envelope (low-passed 'therapy on' signal) per 10 s block
    b, a = signal.butter(2, 30, fs=FS)
    r = signal.lfilter(b, a, ref)
    B = 10 * FS
    for k in range(0, y.shape[1], B):
        rr = r[k:k + B] - r[k:k + B].mean()
        if (rr ** 2).sum() > 1e-6:
            yy = y[:, k:k + B] - y[:, k:k + B].mean(1, keepdims=True)
            beta = yy @ rr / (rr @ rr)
            y[:, k:k + B] -= beta[:, None] * rr[None]
    # 3) 0.5-45 Hz band-pass + clip large slow transients
    b, a = signal.butter(3, [0.5, 45], "bandpass", fs=FS)
    return signal.filtfilt(b, a, y, axis=1)


def raw_bp(x):
    b, a = signal.butter(3, [0.5, 70], "bandpass", fs=FS)
    return signal.filtfilt(b, a, x[:1].astype(np.float64), axis=1)


# ------------------------------------------------------------------ features (per window, per channel)
BANDS = [(0.5, 3), (3, 8), (8, 13), (13, 30), (30, 45)]
def features(y):
    nw = (y.shape[1] - WIN) // HOP + 1
    st = np.lib.stride_tricks.sliding_window_view(y, WIN, axis=1)[:, ::HOP][:, :nw]   # ch x win x WIN
    ll = np.abs(np.diff(st, axis=2)).sum(2)
    neo = np.mean(st[:, :, 1:-1] ** 2 - st[:, :, :-2] * st[:, :, 2:], axis=2)
    rms = st.std(2)
    F = np.fft.rfft(st * np.hanning(WIN), axis=2); P = np.abs(F) ** 2; f = np.fft.rfftfreq(WIN, 1 / FS)
    bp = np.stack([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in BANDS], -1)
    tot = bp.sum(-1) + 1e-9
    m = (f >= 2) & (f <= 30)
    pk = P[:, :, m].max(2) / (P[:, :, m].mean(2) + 1e-9)          # spectral peakiness = rhythmicity
    # autocorrelation rhythmicity: max autocorr at lags 33-500 ms
    ac = np.fft.irfft(np.abs(np.fft.rfft(st - st.mean(2, keepdims=True), 2 * WIN, axis=2)) ** 2, axis=2)[:, :, :WIN]
    ac = ac / (ac[:, :, :1] + 1e-9)
    rh = ac[:, :, int(0.033 * FS):int(0.5 * FS)].max(2)
    kurt = ((st - st.mean(2, keepdims=True)) ** 4).mean(2) / (rms ** 4 + 1e-9)
    return dict(ll=ll, neo=neo, rms=rms, bp=bp, rel=bp / tot[..., None], pk=pk, rh=rh, kurt=kurt)


def baseline_norm(Fd, nb=60):
    """z-score each feature against the patient's own first 30 s (60 windows) - their 'calm' baseline."""
    out = {}
    for k, v in Fd.items():
        lv = np.log(np.abs(v) + 1e-9) if k in ("ll", "neo", "rms", "bp") else v
        mu = np.median(lv[:, :nb], axis=1, keepdims=True)
        sd = 1.4826 * np.median(np.abs(lv[:, :nb] - mu), axis=1, keepdims=True) + 1e-3
        out[k] = (lv - mu) / sd
    return out


def feat_matrix(Z):
    """Window x feature matrix: channel-max and channel-2nd-max of each z feature."""
    cols = []
    for k in ("ll", "neo", "rms", "pk", "rh", "kurt"):
        s = np.sort(Z[k], axis=0); cols += [s[-1], s[-2]]
    for b in range(len(BANDS)):
        s = np.sort(Z["bp"][..., b], axis=0); cols += [s[-1], s[-2]]
        s = np.sort(Z["rel"][..., b], axis=0); cols += [s[-1]]
    return np.stack(cols, 1)


def window_labels(lab):
    nw = (len(lab) - WIN) // HOP + 1
    st = np.lib.stride_tricks.sliding_window_view(lab, WIN)[::HOP][:nw]
    return st.mean(1) > 0.5


SEIZ_KINDS = ["spike_wave", "rhythmic", "fast_onset"]
def draw_seizure(rng, force=False):
    if force or rng.random() < P_SEIZ:
        return (rng.uniform(40, SESS_S - 30), rng.uniform(15, 60), SEIZ_KINDS[rng.integers(3)])
    return None


def process(rng, force=None):
    sz = draw_seizure(rng, force=bool(force))
    x, pulses, ref, lab = make_session(rng, sz)
    y = clean(x, pulses, ref)
    Fd = features(y); Z = baseline_norm(Fd)
    yr = raw_bp(x)                          # what A09 saw: no cleaning, single channel
    llr = np.abs(np.diff(yr[0])).reshape(-1)
    nw = Fd["ll"].shape[1]
    st = np.lib.stride_tricks.sliding_window_view(yr[0], WIN)[::HOP][:nw]
    ll0 = np.abs(np.diff(st, axis=1)).sum(1)
    # D0 baseline: from the first 4 s (as in A09), before therapy starts
    d0 = ll0 / np.median(ll0[:8])
    d1 = np.max(Fd["ll"] / np.median(Fd["ll"][:, :60], axis=1, keepdims=True), axis=0)
    return dict(X=feat_matrix(Z), d0=d0, d1=d1, Z=Z, wl=window_labels(lab), sz=sz)


def rule_D2(Z):
    """combined rule: per channel, mean z of {line length, Teager energy, 3-30 Hz power}, counted only where the
    window is rhythmic (spectral peakiness or autocorrelation z > 1) and not blink-like (kurtosis z < 8); max over channels."""
    th = (Z["bp"][..., 1] + Z["bp"][..., 2] + Z["bp"][..., 3]) / 3
    comb = (Z["ll"] + Z["neo"] + th) / 3
    gate = (np.maximum(Z["pk"], Z["rh"]) > 1.0) & (Z["kurt"] < 8)
    return np.max(np.where(gate, comb, -5), axis=0)


def events(score, thr, k_of_n=(2, 3)):
    """Alarm when k of the last n windows exceed thr. Returns per-window alarm flags."""
    a = (score > thr).astype(int)
    k, n = k_of_n
    c = np.convolve(a, np.ones(n, int))[:len(a)]
    return c >= k


def evaluate(scores, wls, szs, thr, k_of_n=(2, 3), refractory_s=60):
    """Per-seizure sensitivity + latency; false alarms per hour (alarm with no seizure; 60 s pause = refractory)."""
    det, lat, fa, hours = 0, [], 0, 0.0
    nseiz = 0
    for s, wl, sz in zip(scores, wls, szs):
        al = events(s, thr, k_of_n)
        tw = (np.arange(len(s)) * HOP + WIN) / FS        # time at end of each window
        hours += SESS_S / 3600
        k = 0; caught = False
        while k < len(al):
            if al[k]:
                t = tw[k]
                if sz is not None and sz[0] <= t <= sz[0] + sz[1] + 2:
                    if not caught:
                        caught = True; lat.append(t - sz[0])
                elif t > 30:                               # after the 30 s baseline period
                    fa += 1
                k += int(refractory_s * FS / HOP)
            else:
                k += 1
        if sz is not None:
            nseiz += 1; det += caught
    return det / max(nseiz, 1), (np.median(lat) if lat else np.nan), (np.percentile(lat, 90) if lat else np.nan), fa / hours, nseiz, lat


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(2026)
    # ---------- training set (separate sessions, 50 % with seizure) for the classifier and for thresholds
    TR = [process(rng, force=(i % 2 == 0)) for i in range(240)]
    print(f"train built {time.time()-t0:.0f} s", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xtr = np.concatenate([d["X"][60:] for d in TR]); ytr = np.concatenate([d["wl"][60:] for d in TR])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15,
                                         class_weight={0: 1, 1: 3}, random_state=0).fit(Xtr, ytr)
    # thresholds chosen on TRAINING data: lowest threshold with <= 0.2 false alarms / hour
    def pick(scores_list, candidates, k_of_n=(2, 3), target_fa=0.2):
        best = candidates[-1]
        for th in candidates:
            se, _, _, fa, _, _ = evaluate(scores_list, [d["wl"] for d in TR], [d["sz"] for d in TR], th, k_of_n)
            if fa <= target_fa:
                best = th; break
        return best
    tr_scores = {"D0": [d["d0"] for d in TR], "D1": [d["d1"] for d in TR], "D2": [rule_D2(d["Z"]) for d in TR],
                 "D3": [clf.predict_proba(d["X"])[:, 1] for d in TR]}
    THR = {"D0": 2.0}   # A09's fixed rule
    THR["D1"] = pick(tr_scores["D1"], np.arange(1.5, 6.01, 0.1))
    THR["D2"] = pick(tr_scores["D2"], np.arange(0.5, 8.01, 0.1))
    THR["D3"] = pick(tr_scores["D3"], np.arange(0.3, 0.995, 0.01))
    print("thresholds", THR, f"{time.time()-t0:.0f} s", flush=True)
    # ---------- test: 2000 new sessions
    TE_scores = {k: [] for k in THR}; wls = []; szs = []
    rng = np.random.default_rng(99)
    for i in range(2000):
        d = process(rng)
        TE_scores["D0"].append(d["d0"]); TE_scores["D1"].append(d["d1"]); TE_scores["D2"].append(rule_D2(d["Z"]))
        TE_scores["D3"].append(clf.predict_proba(d["X"])[:, 1]); wls.append(d["wl"]); szs.append(d["sz"])
        if i % 200 == 0:
            print(f"test {i} {time.time()-t0:.0f} s", flush=True)
    names = {"D0": "A09 line length (1 ch, no cleaning)", "D1": "line length, cleaned, all channels",
             "D2": "combined LL + Teager + band power + rhythm", "D3": "small classifier (boosted trees)"}
    rows = []; lats = {}
    for k in THR:
        se, ml, p90, fa, ns, lat = evaluate(TE_scores[k], wls, szs, THR[k])
        lats[k] = lat
        by = {}
        for kind in SEIZ_KINDS:
            idx = [i for i, s in enumerate(szs) if s is not None and s[2] == kind]
            by[kind] = evaluate([TE_scores[k][i] for i in idx], [wls[i] for i in idx], [szs[i] for i in idx], THR[k])[0]
        rows.append(dict(detector=k, description=names[k], threshold=round(float(THR[k]), 3), seizures_tested=ns,
                         sensitivity=round(se, 3), sens_spike_wave=round(by["spike_wave"], 3), sens_rhythmic=round(by["rhythmic"], 3),
                         sens_fast_onset=round(by["fast_onset"], 3), median_latency_s=round(ml, 2), p90_latency_s=round(p90, 2),
                         false_pauses_per_hour=round(fa, 3), false_pauses_per_20min_session=round(fa / 3, 3)))
        print(rows[-1], flush=True)
    import csv
    with open(HERE / "M3_seizure_detectors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # ROC-like curves: sensitivity vs false pauses/hour, sweeping the threshold
    curves = {}
    sweeps = {"D0": np.arange(1.2, 6, 0.2), "D1": np.arange(1.2, 8, 0.2), "D2": np.arange(0.5, 8, 0.25), "D3": np.r_[np.arange(0.05, 0.95, 0.05), 0.97, 0.99, 0.995]}
    for k, sw in sweeps.items():
        pts = []
        for th in sw:
            se, _, _, fa, _, _ = evaluate(TE_scores[k], wls, szs, th)
            pts.append((fa, se))
        curves[k] = pts
    json.dump(dict(rows=rows, curves=curves, lat={k: list(map(float, v)) for k, v in lats.items()}, thr={k: float(v) for k, v in THR.items()}),
              open(HERE / "M3_seizure_detectors.json", "w"))
    # example trace figure
    rng = np.random.default_rng(5)
    x, pulses, ref, lab = make_session(rng, (150, 40, "rhythmic"))
    y = clean(x, pulses, ref)
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    tt = np.arange(x.shape[1]) / FS; sl = (tt > 140) & (tt < 165)
    focal = np.argmax(np.abs(y[:, int(160 * FS):int(162 * FS)]).max(1))
    axs[0].plot(tt[sl], x[focal, sl], lw=0.5, color="#888"); axs[0].set_ylabel("raw EEG (uV)")
    axs[0].set_title("Raw EEG during therapy: 200 Hz pulse pick-up hides the seizure")
    axs[1].plot(tt[sl], y[focal, sl], lw=0.7, color="#2f7bbf"); axs[1].set_ylabel("cleaned EEG (uV)")
    axs[1].axvline(150, color="r", ls="--"); axs[1].text(150.3, axs[1].get_ylim()[1] * 0.8, "seizure starts", color="r")
    axs[1].set_title("After pulse blanking + burst-envelope regression"); axs[1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(HERE / "figures" / "M3_eeg_cleaning_example.png", dpi=200); plt.close(fig)
    print(f"done {time.time()-t0:.0f} s")
