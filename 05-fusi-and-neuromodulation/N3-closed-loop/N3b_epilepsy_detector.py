"""
N3b: EEG seizure detection for closed-loop (responsive) helmet stimulation, and how much a
faster/better detector helps.

1. Re-check the A09 line-length detector on A09's own fake EEG (validation of the 72% number).
2. A harder, more realistic fake EEG set:
   * background: Jansen-Rit cortical column (Jansen & Rit 1995; alpha ~10 Hz) + pink noise
   * seizure: a second Jansen-Rit column (the focus) whose excitatory gain A ramps 3.25 -> 3.6-5.0
     and inhibitory rate b drops 50 -> 30-50 /s, so the rhythm grows and slows from ~9 Hz to
     ~4-7 Hz (Wendling 2002 used the same kind of parameter change). Seen at the scalp with a
     random gain, so some seizures are faint (signal-to-background RMS 0.4-4).
   * artifacts that fool simple detectors: EMG bursts, chewing (rhythmic EMG), blinks,
     electrode pops, slow movement drift. Rates are ASSUMPTIONS for a seated patient.
   300 sessions x 10 min (50 h), half with one seizure (20-120 s). Train on 150 sessions,
   test on the other 150.
3. Detectors (single channel, fs 250 Hz):
   * LL-A09: line length over 1 s, alarm if > 2.0 x baseline of first 4 s (exactly A09).
   * LL-adaptive: line length over 2 s, normalized to the session's first 2 min (median/MAD).
   * Multi-feature: 14 features per 2 s window (0.5 s step): line length, 5 band powers,
     relative powers, spectral entropy, Hjorth mobility/complexity, rhythmicity (autocorrelation
     peak), nonlinear energy, kurtosis; each normalized to the session's first 2 min; gradient-
     boosted trees (scikit-learn); alarm after 3 windows in a row above threshold.
   Report: sensitivity, false alarms per hour, latency from electrographic onset.
4. Responsive-stimulation abort model: after detection + delivery delay, each 5 s LIFU burst
   ends the seizure with probability p (ASSUMPTION, swept 0.2-0.6; no human per-event LIFU abort
   rate is published). Output: seizure time saved and helmet ON time vs. continuous stimulation.

Run: python N3b_epilepsy_detector.py   (~5-8 min)
"""
import time
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, welch, lfilter
import n3_common as N

plt = N.style()
FS_SIM, FS = 1000, 250
T_SESS = 600.0
import os
N_SESS = int(os.environ.get('N_SESS', 240))
P_SEIZ = 0.5
BASE_S = 120.0
e0, r_, v0 = 2.5, 0.56, 6.0
a_, C_ = 100., 135.
B_ = 22.


def Sg(v):
    return 2 * e0 / (1 + np.exp(r_ * (v0 - v)))


def jansen_rit(P, n, seed):
    """P: dict of per-column arrays on, ramp, dur, Apk, bpk (on = inf for no seizure).
    Simulates at FS_SIM, high-passes 0.5 Hz, anti-alias filters at 100 Hz and decimates to FS in
    10 s chunks (keeps memory small). Returns (m, n/4) float32 of y1-y2 (mV)."""
    rng = np.random.default_rng(seed)
    m = len(P["on"]); dt = 1.0 / FS_SIM; dec = FS_SIM // FS
    sos = np.vstack([butter(2, 0.5, "highpass", fs=FS_SIM, output="sos"), butter(6, 100, "lowpass", fs=FS_SIM, output="sos")])
    zi = None
    y = np.zeros((6, m)); y[1] = 7.0
    out = np.empty((m, n // dec), np.float32)
    CH = 10000
    buf = np.empty((m, CH))
    for c0 in range(0, n, CH):
        for k in range(CH):
            t = (c0 + k) * dt
            env = np.clip((t - P["on"]) / P["ramp"], 0, 1) * np.clip((P["on"] + P["ramp"] + P["dur"] - t) / 5.0, 0, 1)
            Ai = 3.25 + (P["Apk"] - 3.25) * env
            bi = 50 - (50 - P["bpk"]) * env * env
            p = rng.uniform(120, 320, m)
            y0, y1, y2, y3, y4, y5 = y
            d3 = Ai * a_ * Sg(y1 - y2) - 2 * a_ * y3 - a_ * a_ * y0
            d4 = Ai * a_ * (p + 0.8 * C_ * Sg(C_ * y0)) - 2 * a_ * y4 - a_ * a_ * y1
            d5 = B_ * bi * 0.25 * C_ * Sg(0.25 * C_ * y0) - 2 * bi * y5 - bi * bi * y2
            y[0] += dt * y3; y[1] += dt * y4; y[2] += dt * y5
            y[3] += dt * d3; y[4] += dt * d4; y[5] += dt * d5
            buf[:, k] = y[1] - y[2]
        if zi is None:
            from scipy.signal import sosfilt_zi
            zi = np.repeat(sosfilt_zi(sos)[:, None, :], m, axis=1) * buf[None, :, 0:1].transpose(0, 1, 2)
        yf, zi = sosfilt(sos, buf, axis=1, zi=zi)
        out[:, c0 // dec:(c0 + CH) // dec] = yf[:, ::dec]
    return out


def make_dataset(seed=7, n_sess=N_SESS, T=T_SESS):
    rng = np.random.default_rng(seed)
    n = int(T * FS_SIM)
    m = 2 * n_sess
    P = dict(on=np.full(m, np.inf), ramp=np.ones(m), dur=np.zeros(m), Apk=np.full(m, 3.25), bpk=np.full(m, 50.0))
    meta = []
    for s in range(n_sess):
        if rng.random() < P_SEIZ:
            on = rng.uniform(BASE_S + 30, T - 140); dur = rng.uniform(20, 120)
            ramp = rng.uniform(3, 15); Apk = rng.uniform(3.6, 5.0); bpk = rng.uniform(30, 50)
            j = 2 * s + 1
            P["on"][j], P["ramp"][j], P["dur"][j], P["Apk"][j], P["bpk"][j] = on, ramp, dur, Apk, bpk
            # electrographic onset/offset: when A passes 3.5
            f = (3.5 - 3.25) / (Apk - 3.25)
            onset = on + f * ramp; offset = on + ramp + dur - f * 5.0
            typ = rng.choice(["slowing", "lvfa", "spikewave"], p=[0.4, 0.3, 0.3])
            if typ == "lvfa":
                onset = on          # low-voltage fast activity starts at the ramp start
            meta.append(dict(session=s, seizure=True, onset=onset, offset=offset, A_peak=Apk, b_peak=bpk, type=typ, on=on))
        else:
            meta.append(dict(session=s, seizure=False, onset=None, offset=None))
    t0 = time.time()
    raw = jansen_rit(P, n, seed + 1)
    print(f"Jansen-Rit {m} columns x {T:.0f} s: {time.time() - t0:.0f} s")
    nn = raw.shape[1]; tt = np.arange(nn) / FS
    X = np.zeros((n_sess, nn), np.float32)
    for s in range(n_sess):
        bg = raw[2 * s].astype(np.float64); fo = raw[2 * s + 1].astype(np.float64)
        bg = 18 * bg / bg[int(10 * FS): int(BASE_S * FS)].std()
        fo = fo / fo[int(10 * FS): int(BASE_S * FS)].std()
        gain = np.exp(rng.uniform(np.log(0.4), np.log(4.0)))     # seizure-to-background RMS at peak
        meta[s]["gain"] = gain
        x = bg + 18 * 0.25 * fo        # the focus adds its normal rhythm at 25% weight
        if meta[s]["seizure"]:
            i0, i1 = int(meta[s]["onset"] * FS), int(meta[s]["offset"] * FS)
            k = gain / max(fo[i0:i1].std(), 1e-6)
            mask = np.zeros(nn); mask[i0 - int(8 * FS):i1 + int(8 * FS)] = 1
            mask = np.convolve(mask, np.ones(4 * FS) / (4 * FS), "same")
            w = 0.25 + (max(k, 0.25) - 0.25) * mask
            typ = meta[s]["type"]
            if typ == "spikewave":
                # generalized-style 2.5-4 Hz spike-and-wave (sharp spike + slow wave), like A09's but
                # with realistic shape and the same random size; replaces the Jansen-Rit pattern
                f_sw = rng.uniform(2.5, 4.0); tl = (np.arange(nn) / FS) * f_sw
                ph = tl % 1.0
                sw = 2.2 * np.exp(-((ph - 0.08) / 0.03) ** 2) * -1 + 0.8 * np.sin(np.pi * np.clip((ph - 0.15) / 0.85, 0, 1))
                sw = (sw - sw.mean()) / sw.std()
                env = np.clip((tl / f_sw - meta[s]["onset"]) / 2.0, 0, 1) * np.clip((meta[s]["offset"] - tl / f_sw) / 2.0, 0, 1)
                x = bg + 18 * 0.25 * fo + 18 * gain * env * sw
            else:
                x = bg + 18 * w * fo
                if typ == "lvfa":
                    d_l = rng.uniform(5, 15)
                    j0 = int(meta[s]["on"] * FS); j1 = min(j0 + int(d_l * FS), nn)
                    sos_f = butter(4, [rng.uniform(18, 25), rng.uniform(30, 45)], "bandpass", fs=FS, output="sos")
                    lv = sosfilt(sos_f, rng.normal(0, 1, j1 - j0 + 300))[300:]
                    x[j0:j1] += 18 * 0.6 * gain * lv / lv.std() * np.hanning(j1 - j0) ** 0.5
        pk = np.cumsum(rng.normal(0, 1, nn)); pk = lfilter([1, -1], [1, -0.995], pk); pk *= 8 / pk.std()
        x = x + pk + rng.normal(0, 2, nn)
        x = add_artifacts(x, tt, rng, meta[s])
        X[s] = x
    return X, meta


def add_artifacts(x, tt, rng, m):
    nn = len(x); T = nn / FS
    sos_emg = butter(4, [20, 100], "bandpass", fs=FS, output="sos")
    arts = []
    for kind, rate_h, dur_rng in [("emg", 30, (1, 8)), ("chew", 4, (3, 10)), ("blink", 300, (0.3, 0.4)),
                                  ("pop", 3, (1, 1)), ("move", 10, (2, 6)),
                                  ("drowsy", 6, (10, 60)), ("alphaburst", 6, (5, 30))]:
        k = rng.poisson(rate_h * T / 3600)
        for _ in range(k):
            d = rng.uniform(*dur_rng); st = rng.uniform(2, T - d - 3)
            i0, i1 = int(st * FS), int((st + d) * FS)
            L = i1 - i0
            if kind == "emg":
                e = sosfilt(sos_emg, rng.normal(0, 1, L + 200))[200:]
                x[i0:i1] += rng.uniform(10, 50) * e / e.std() * np.hanning(L)
            elif kind == "chew":
                e = sosfilt(sos_emg, rng.normal(0, 1, L + 200))[200:]
                f = rng.uniform(1, 2)
                x[i0:i1] += rng.uniform(20, 60) * e / e.std() * (np.sin(2 * np.pi * f * np.arange(L) / FS) > 0.3)
            elif kind == "blink":
                x[i0:i1] += rng.uniform(15, 60) * np.hanning(L)
            elif kind == "pop":
                amp = rng.uniform(100, 300) * rng.choice([-1, 1])
                L2 = min(int(2 * FS), nn - i0)
                x[i0:i0 + L2] += amp * np.exp(-np.arange(L2) / (0.3 * FS))
            elif kind == "move":
                x[i0:i1] += rng.uniform(30, 80) * np.sin(np.pi * np.arange(L) / L) * np.sin(2 * np.pi * rng.uniform(0.3, 1) * np.arange(L) / FS)
            elif kind == "drowsy":       # drowsiness: theta rises (non-epileptic slowing)
                sos_t = butter(4, [4, 7], "bandpass", fs=FS, output="sos")
                e = sosfilt(sos_t, rng.normal(0, 1, L + 500))[500:]
                x[i0:i1] += rng.uniform(10, 30) * e / e.std() * np.hanning(L)
            elif kind == "alphaburst":   # eyes-closed alpha bursts (rhythmic, high amplitude, normal)
                sos_a = butter(4, [8.5, 11.5], "bandpass", fs=FS, output="sos")
                e = sosfilt(sos_a, rng.normal(0, 1, L + 500))[500:]
                x[i0:i1] += rng.uniform(15, 40) * e / e.std() * np.hanning(L)
            arts.append((kind, st, d))
    m["artifacts"] = len(arts)
    return x


# ---------------- features ----------------
WIN, STEP = 2.0, 0.5
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 70)]
FEAT_NAMES = ["line_length", "p_delta", "p_theta", "p_alpha", "p_beta", "p_gamma", "rel_theta", "rel_beta_gamma",
              "spec_entropy", "hjorth_mob", "hjorth_comp", "rhythmicity", "nonlin_energy", "kurtosis"]


def window_features(x):
    w = int(WIN * FS); st = int(STEP * FS)
    nw = (len(x) - w) // st + 1
    idx = np.arange(w)[None, :] + st * np.arange(nw)[:, None]
    W = x[idx].astype(np.float64)
    W = W - W.mean(1, keepdims=True)
    ll = np.abs(np.diff(W, axis=1)).mean(1)
    spec = np.abs(np.fft.rfft(W * np.hanning(w), axis=1)) ** 2
    f = np.fft.rfftfreq(w, 1 / FS)
    bp = np.stack([spec[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in BANDS], 1) + 1e-9
    tot = spec[:, (f >= 1) & (f < 70)].sum(1) + 1e-9
    pn = spec[:, (f >= 1) & (f < 70)] / tot[:, None]
    sent = -(pn * np.log(pn + 1e-12)).sum(1) / np.log(pn.shape[1])
    d1 = np.diff(W, axis=1); d2 = np.diff(d1, axis=1)
    v0, v1, v2 = W.var(1) + 1e-9, d1.var(1) + 1e-9, d2.var(1) + 1e-9
    mob = np.sqrt(v1 / v0); comp = np.sqrt(v2 / v1) / mob
    # rhythmicity: max autocorrelation at lags 0.1-0.5 s (2-10 Hz), from the power spectrum
    ac = np.fft.irfft(np.abs(np.fft.rfft(W, n=2 * w, axis=1)) ** 2, axis=1)[:, :w]
    ac = ac / (ac[:, :1] + 1e-9)
    rhy = ac[:, int(0.1 * FS):int(0.5 * FS)].max(1)
    ne = (W[:, 1:-1] ** 2 - W[:, :-2] * W[:, 2:]).mean(1)
    kur = ((W ** 4).mean(1) / (v0 ** 2))
    F = np.column_stack([np.log(ll), np.log(bp), np.log(bp[:, 1] / tot), np.log((bp[:, 3] + bp[:, 4]) / tot),
                         sent, mob, comp, rhy, np.log(np.abs(ne) + 1e-6), np.log(kur)])
    tc = (np.arange(nw) * st + w) / FS     # window END time (causal: decision available then)
    return F, tc


def normalize(F, tc):
    base = tc <= BASE_S
    med = np.median(F[base], 0); mad = np.median(np.abs(F[base] - med), 0) * 1.4826 + 1e-6
    return (F - med) / mad


def labels(tc, m):
    if not m["seizure"]:
        return np.zeros(len(tc), int)
    return ((tc >= m["onset"] + 1.0) & (tc <= m["offset"])).astype(int)


def events(score, tc, thr, m, k_consec=3, refractory=30.0):
    """Return (detected, latency_s, n_false_alarms, nonseizure_hours)."""
    above = score > thr
    run = np.convolve(above.astype(int), np.ones(k_consec, int), "full")[:len(above)] >= k_consec
    alarms = []; last = -1e9
    for i in np.where(run)[0]:
        if tc[i] - last >= refractory:
            alarms.append(tc[i]); last = tc[i]
    alarms = np.array(alarms)
    T = tc[-1] - BASE_S
    if m["seizure"]:
        win = (alarms >= m["onset"]) & (alarms <= m["offset"] + 10)
        det = win.any(); lat = alarms[win][0] - m["onset"] if det else np.nan
        fa = int(((alarms > BASE_S) & ~win & ~((alarms >= m["onset"] - 5) & (alarms <= m["offset"] + 30))).sum())
        nsh = (T - (m["offset"] - m["onset"]) - 35) / 3600
    else:
        det, lat = None, np.nan
        fa = int((alarms > BASE_S).sum()); nsh = T / 3600
    return det, lat, fa, nsh


def evaluate(scores, tcs, metas, thr, k_consec=3):
    det, lat, fa, hrs = [], [], 0, 0
    for sc, tc, m in zip(scores, tcs, metas):
        d, l, f, h = events(sc, tc, thr, m, k_consec)
        if d is not None:
            det.append(d); lat.append(l)
        fa += f; hrs += h
    det = np.array(det); lat = np.array(lat)
    return det.mean(), fa / hrs, np.nanmedian(lat), lat


# ---------------- A09 check ----------------
def a09_check(n=4000, seed=13):
    rng = np.random.default_rng(seed)
    EEG_FS = 250

    def eeg(seconds, seizure_at=None):
        nn = int(seconds * EEG_FS)
        x = np.cumsum(rng.normal(0, 1, nn)); x -= np.convolve(x, np.ones(50) / 50, "same"); x *= 20 / x.std()
        if seizure_at is not None:
            i0 = int(seizure_at * EEG_FS); t = np.arange(nn - i0) / EEG_FS
            x[i0:] += 150 * np.sign(np.sin(2 * np.pi * 3 * t)) * (1 - np.exp(-t / 2))
        return x
    caught, lat, fp_sess = 0, [], 0
    nseiz = 0; nfull = 0; caught_full = 0
    for s in range(n):
        st = rng.uniform(5, 120) if s % 2 == 0 else None
        x = eeg(120.0, st)
        base = np.abs(np.diff(x[:EEG_FS * 4])).sum() / 4
        fired = None
        for t in range(1, 120):
            ll = np.abs(np.diff(x[(t - 1) * EEG_FS:t * EEG_FS])).sum()
            if ll > 2.0 * base:
                fired = t; break
        if st is not None:
            nseiz += 1
            if fired is not None and fired >= st:
                caught += 1; lat.append(fired - st)
            if st <= 100:
                nfull += 1
                if fired is not None and fired >= st:
                    caught_full += 1
        elif fired is not None:
            fp_sess += 1
    print(f"A09 generator: seizures starting by 100 s (>= 20 s left in the session): {caught_full}/{nfull}")
    return caught / nseiz, np.median(lat), fp_sess / (n / 2)


def main():
    t0 = time.time()
    rows = []
    sens, lat_med, fp = a09_check()
    print(f"A09 generator, line length alone: sensitivity {sens:.3f}, median latency {lat_med:.2f} s, false-alarm sessions {fp:.3f}")
    rows.append(dict(scenario="Epilepsy", dataset="A09 fake EEG (3 Hz 150 uV square wave)", detector="LL-A09 (1 s, 2x first 4 s)",
                     sensitivity=round(sens, 3), fa_per_h="", median_latency_s=round(lat_med, 2), note="detector alone, no safety loop"))

    X, meta = make_dataset()
    print(f"dataset built {time.time() - t0:.0f}s; seizures {sum(m['seizure'] for m in meta)}")
    feats, tcs, labs = [], [], []
    for s in range(len(meta)):
        F, tc = window_features(X[s])
        feats.append(normalize(F, tc)); tcs.append(tc); labs.append(labels(tc, meta[s]))
    tr = np.arange(len(meta)) < len(meta) // 2
    te = ~tr
    Xtr = np.concatenate([feats[i] for i in np.where(tr)[0]]); ytr = np.concatenate([labs[i] for i in np.where(tr)[0]])
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_curve, roc_auc_score
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                         class_weight="balanced", random_state=0)
    t1 = time.time(); clf.fit(Xtr, ytr); print(f"trained in {time.time() - t1:.1f}s on {len(ytr)} windows")
    te_idx = np.where(te)[0]
    tr_idx = np.where(tr)[0]
    # cross-validated training scores (3 folds by session) -> pick thresholds without touching the test set
    cv_scores = {}
    folds = np.array_split(tr_idx, 3)
    for f in folds:
        rest = np.setdiff1d(tr_idx, f)
        c2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced", random_state=0)
        c2.fit(np.concatenate([feats[i] for i in rest]), np.concatenate([labs[i] for i in rest]))
        for i in f:
            cv_scores[i] = c2.predict_proba(feats[i])[:, 1]
    meta_tr = [meta[i] for i in tr_idx]; tcs_tr = [tcs[i] for i in tr_idx]
    def pick_thr(sc_tr, k=3, fa_max=0.5):
        allsc = np.concatenate(sc_tr)
        best = None
        for th in np.unique(np.percentile(allsc, np.linspace(50, 99.97, 70))):
            se, fah, _, _ = evaluate(sc_tr, tcs_tr, meta_tr, th, k)
            if fah <= fa_max and (best is None or se > best[1] or (se == best[1] and th < best[0])):
                best = (th, se)
        return best[0] if best else np.percentile(allsc, 99.97)
    thr_train = {"Multi-feature + boosted trees": pick_thr([cv_scores[i] for i in tr_idx]),
                 "LL adaptive (2 s, z-score)": pick_thr([feats[i][:, 0] for i in tr_idx])}
    print("thresholds picked on training sessions:", thr_train)
    # unseen seizure type: train without spike-wave seizures, test on spike-wave ones
    tr_nosw = [i for i in tr_idx if meta[i].get("type") != "spikewave"]
    c3 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced", random_state=0)
    c3.fit(np.concatenate([feats[i] for i in tr_nosw]), np.concatenate([labs[i] for i in tr_nosw]))
    score_mf = [clf.predict_proba(feats[i])[:, 1] for i in te_idx]
    score_ll = [feats[i][:, 0] for i in te_idx]            # normalized log line length (2 s)
    # inference time per window
    t1 = time.time(); [clf.predict_proba(feats[te_idx[0]][:1]) for _ in range(200)]
    inf_ms = (time.time() - t1) / 200 * 1e3
    print(f"classifier inference {inf_ms:.2f} ms per window")
    # LL-A09 on this dataset: 1 s windows, threshold x first 4 s
    score_a09, tc_a09 = [], []
    for i in te_idx:
        x = X[i]; base = np.abs(np.diff(x[BASE_S_IDX0():BASE_S_IDX0() + 4 * FS])).sum() / 4
        nwin = len(x) // FS
        ll = np.array([np.abs(np.diff(x[k * FS:(k + 1) * FS])).sum() for k in range(nwin)]) / base
        score_a09.append(ll); tc_a09.append((np.arange(nwin) + 1.0))
    tcs_te = [tcs[i] for i in te_idx]; meta_te = [meta[i] for i in te_idx]
    yte = np.concatenate([labs[i] for i in te_idx])
    auc_mf = roc_auc_score(yte, np.concatenate(score_mf)); auc_ll = roc_auc_score(yte, np.concatenate(score_ll))
    y_a09 = np.concatenate([labels(tc_a09[j] + 1.0, meta_te[j]) for j in range(len(te_idx))])
    auc_a09 = roc_auc_score(y_a09, np.concatenate(score_a09))
    print(f"window AUC: multi-feature {auc_mf:.3f}, LL-adaptive {auc_ll:.3f}, LL-A09 {auc_a09:.3f}")

    # event-level curves: sweep thresholds
    curves = {}
    for name, sc, tc, k in [("LL-A09 (1 s, x first 4 s)", score_a09, tc_a09, 1),
                            ("LL adaptive (2 s, z-score)", score_ll, tcs_te, 3),
                            ("Multi-feature + boosted trees", score_mf, tcs_te, 3)]:
        allsc = np.concatenate(sc)
        thrs = np.unique(np.percentile(allsc, np.linspace(50, 99.97, 70)))
        cv = []
        for th in thrs:
            se, fah, lm, _ = evaluate(sc, tc, meta_te, th, k)
            cv.append((th, se, fah, lm))
        curves[name] = np.array(cv)
    # operating points
    op = {}
    ss = curves["LL-A09 (1 s, x first 4 s)"]
    se, fah, lm, lat_a = evaluate(score_a09, tc_a09, meta_te, 2.0, 1)
    op["LL-A09 (1 s, x first 4 s)"] = (2.0, se, fah, lm, lat_a)
    for name, sc, tc in [("LL adaptive (2 s, z-score)", score_ll, tcs_te), ("Multi-feature + boosted trees", score_mf, tcs_te)]:
        th = thr_train[name]          # chosen on training sessions for <= 0.5 false alarms/h
        se, fah, lm, lat = evaluate(sc, tc, meta_te, th, 3)
        op[name] = (th, se, fah, lm, lat)
    for name, (th, se, fah, lm, lat) in op.items():
        print(f"{name}: thr {th:.3g} sens {se:.3f} FA/h {fah:.2f} median latency {lm:.2f} s")
        rows.append(dict(scenario="Epilepsy", dataset="Jansen-Rit + artifacts, 75 test sessions (12.5 h)" if False else f"Jansen-Rit + artifacts, {len(te_idx)} test sessions ({len(te_idx) * T_SESS / 3600:.1f} h)",
                         detector=name, sensitivity=round(se, 3), fa_per_h=round(fah, 2), median_latency_s=round(lm, 2),
                         note=f"window AUC {dict(zip(['LL-A09 (1 s, x first 4 s)', 'LL adaptive (2 s, z-score)', 'Multi-feature + boosted trees'], [auc_a09, auc_ll, auc_mf]))[name]:.3f}"))
    # sensitivity by seizure gain (faint vs strong)
    gains = np.array([m["gain"] for m in meta_te if m["seizure"]])
    det_by = {}
    for name in ["LL adaptive (2 s, z-score)", "Multi-feature + boosted trees"]:
        sc = score_ll if "LL" in name else score_mf
        th = op[name][0]
        d = [events(s_, t_, th, m_)[0] for s_, t_, m_ in zip(sc, tcs_te, meta_te) if m_["seizure"]]
        det_by[name] = np.array(d)
    faint = gains < 1.0
    for name, d in det_by.items():
        print(f"{name}: faint (<1x bg) {d[faint].mean():.2f} (n={faint.sum()}), strong {d[~faint].mean():.2f}")
        rows.append(dict(scenario="Epilepsy", dataset="faint seizures only (peak RMS < 1x background)", detector=name,
                         sensitivity=round(d[faint].mean(), 3), fa_per_h="", median_latency_s="", note=f"n={faint.sum()}"))
    types = np.array([m["type"] for m in meta_te if m["seizure"]])
    for name in ["LL-A09 (1 s, x first 4 s)", "Multi-feature + boosted trees"]:
        if "A09" in name:
            d = np.array([events(s_, t_, 2.0, m_, 1)[0] for s_, t_, m_ in zip(score_a09, tc_a09, meta_te) if m_["seizure"]])
        else:
            d = det_by[name]
        for ty in ("slowing", "lvfa", "spikewave"):
            print(f"{name} type {ty}: {d[types == ty].mean():.2f} (n={(types == ty).sum()})")
            rows.append(dict(scenario="Epilepsy", dataset=f"seizure type {ty}", detector=name, sensitivity=round(d[types == ty].mean(), 3),
                             fa_per_h="", median_latency_s="", note=f"n={(types == ty).sum()}"))
    sc3 = [c3.predict_proba(feats[i])[:, 1] for i in te_idx]
    d3 = np.array([events(s_, t_, thr_train["Multi-feature + boosted trees"], m_)[0] for s_, t_, m_ in zip(sc3, tcs_te, meta_te) if m_["seizure"]])
    _, fa3, _, _ = evaluate(sc3, tcs_te, meta_te, thr_train["Multi-feature + boosted trees"])
    print(f"never-seen spike-wave seizures: {d3[types == 'spikewave'].mean():.2f}; other types {d3[types != 'spikewave'].mean():.2f}; FA/h {fa3:.2f}")
    rows.append(dict(scenario="Epilepsy", dataset="spike-wave seizures NOT in training (generalization test)", detector="Multi-feature + boosted trees",
                     sensitivity=round(d3[types == "spikewave"].mean(), 3), fa_per_h=round(fa3, 2), median_latency_s="", note=f"n={(types == 'spikewave').sum()}"))
    # feature importance proxy: permutation on test
    from sklearn.inspection import permutation_importance
    Xte = np.concatenate([feats[i] for i in te_idx])
    sub = np.random.default_rng(0).choice(len(Xte), 20000, replace=False)
    pi = permutation_importance(clf, Xte[sub], yte[sub], n_repeats=3, random_state=0, scoring="roc_auc")
    imp = sorted(zip(FEAT_NAMES, pi.importances_mean), key=lambda z: -z[1])
    print("top features", imp[:6])

    # ---------------- responsive stimulation model ----------------
    rng = np.random.default_rng(3)
    nsz = 20000
    dur = np.exp(rng.normal(np.log(60), 0.6, nsz))     # focal seizure duration, median 60 s (ASSUMPTION, typical clinical range 30-120 s)
    deliver_s = 0.1 + 0.5                               # decision->fire latency + ASSUMED neural effect onset
    stim_rows = []
    for name, (th, se, fah, lm, lat) in op.items():
        lat_ok = lat[~np.isnan(lat)]
        for p in [0.2, 0.4, 0.6]:
            red, ontime = [], []
            for i in range(nsz):
                if rng.random() > se:
                    red.append(0.0); ontime.append(0.0); continue
                L = rng.choice(lat_ok) + deliver_s
                if L >= dur[i]:
                    red.append(0.0); ontime.append(0.0); continue
                t = L; on = 0.0; ended = dur[i]
                while t < dur[i]:
                    on += 5.0
                    if rng.random() < p:
                        ended = t + 5.0 * rng.random(); break
                    t += 10.0                        # 5 s ON, 5 s OFF (thermal duty 50% during seizure)
                ended = min(ended, dur[i])
                red.append(1 - ended / dur[i]); ontime.append(min(on, dur[i]))
            red = np.array(red)
            stim_rows.append(dict(scenario="Epilepsy responsive", detector=name, p_abort_per_burst=p,
                                  mean_seizure_time_cut_pct=round(100 * red.mean(), 1),
                                  seizures_cut_by_half_pct=round(100 * (red > 0.5).mean(), 1),
                                  mean_on_s_per_seizure=round(np.mean(ontime), 1),
                                  false_alarm_on_s_per_h=round(fah * 5.0, 1)))
    N.write_csv(N.RES / "N3b_responsive_stim.csv", stim_rows)
    for r in stim_rows:
        print(r)
    N.write_csv(N.RES / "N3b_detector_summary.csv", rows)

    # ---------------- figures ----------------
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    cols = {"LL-A09 (1 s, x first 4 s)": N.C_OFF, "LL adaptive (2 s, z-score)": N.C_RAND, "Multi-feature + boosted trees": N.C_ADAPT}
    aucs = {"LL-A09 (1 s, x first 4 s)": auc_a09, "LL adaptive (2 s, z-score)": auc_ll, "Multi-feature + boosted trees": auc_mf}
    for name, sc, tc in [("LL-A09 (1 s, x first 4 s)", score_a09, tc_a09), ("LL adaptive (2 s, z-score)", score_ll, tcs_te), ("Multi-feature + boosted trees", score_mf, tcs_te)]:
        yy = y_a09 if "A09" in name else yte
        fp_, tp_, _ = roc_curve(yy, np.concatenate(sc))
        axs[0].plot(fp_, tp_, color=cols[name], lw=2, label=f"{name} (AUC {aucs[name]:.2f})")
    axs[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axs[0].set_xlabel("false positive rate (per window)"); axs[0].set_ylabel("true positive rate"); axs[0].legend(fontsize=8.5, loc="lower right")
    axs[0].set_title("Window-level ROC (held-out 75 h... test sessions)".replace("75 h... ", ""))
    for name, cv in curves.items():
        o = np.argsort(cv[:, 2])
        axs[1].plot(np.maximum(cv[o, 2], 0.01), 100 * cv[o, 1], color=cols[name], lw=2, label=name)
        th, se, fah, lm, _ = op[name]
        axs[1].plot(max(fah, 0.01), 100 * se, "o", color=cols[name], ms=8, mec="k")
    axs[1].set_xscale("log"); axs[1].set_xlabel("false alarms per hour (log)"); axs[1].set_ylabel("seizures detected (%)")
    axs[1].axvline(0.5, color="k", ls=":", lw=0.8); axs[1].set_title("Event-level: sensitivity vs false alarms\n(dots = chosen operating point)")
    axs[1].legend(fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(N.FIG / "N3b_seizure_roc.png"); plt.close(fig)

    # example trace: a faint-ish detected seizure
    cand = [j for j, m in enumerate(meta_te) if m["seizure"] and 0.8 < m["gain"] < 2.0]
    j = cand[0] if cand else [j for j, m in enumerate(meta_te) if m["seizure"]][0]
    m = meta_te[j]; x = X[te_idx[j]]; tt = np.arange(len(x)) / FS
    lo, hi = m["onset"] - 30, min(m["offset"] + 30, T_SESS)
    sl = (tt >= lo) & (tt <= hi)
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    axs[0].plot(tt[sl], x[sl], color="k", lw=0.4); axs[0].axvspan(m["onset"], m["offset"], color=N.C_CONT, alpha=0.12, label="true seizure")
    axs[0].set_ylabel("EEG (uV)"); axs[0].legend(loc="upper right", fontsize=9)
    axs[0].set_title(f"Test session: seizure at {m['onset']:.0f} s (peak RMS ~{m['gain']:.1f}x background)")
    tc = tcs_te[j]; slw = (tc >= lo) & (tc <= hi)
    axs[1].plot(tc[slw], score_mf[j][slw], color=N.C_ADAPT, label="multi-feature probability")
    axs[1].axhline(op["Multi-feature + boosted trees"][0], color=N.C_ADAPT, ls=":")
    axs[1].set_ylabel("p(seizure)"); axs[1].legend(loc="upper right", fontsize=9)
    ta = tc_a09[j]; sla = (ta >= lo) & (ta <= hi)
    axs[2].plot(ta[sla], score_a09[j][sla], color=N.C_OFF, label="LL / baseline (A09)")
    axs[2].axhline(2.0, color=N.C_OFF, ls=":"); axs[2].set_ylabel("line-length ratio"); axs[2].set_xlabel("time (s)")
    axs[2].legend(loc="upper right", fontsize=9)
    for ax, (name, sc, tcc, k) in zip(axs[1:], [("Multi-feature + boosted trees", score_mf[j], tc, 3), ("LL-A09 (1 s, x first 4 s)", score_a09[j], ta, 1)]):
        d, l, _, _ = events(sc, tcc, op[name][0], m, k)
        if d:
            ax.axvline(m["onset"] + l, color="k", lw=1.5); ax.text(m["onset"] + l, ax.get_ylim()[1] * 0.9, f"  alarm +{l:.1f} s -> helmet fires", fontsize=9)
    fig.tight_layout(); fig.savefig(N.FIG / "N3b_seizure_timetrace.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = list(op)
    for k_, p in enumerate([0.2, 0.4, 0.6]):
        vals = [next(r["mean_seizure_time_cut_pct"] for r in stim_rows if r["detector"] == nm and r["p_abort_per_burst"] == p) for nm in names]
        ax.bar(np.arange(3) + (k_ - 1) * 0.27, vals, 0.27, label=f"abort chance per 5 s burst {p:.0%}", color=[N.C_OFF, N.C_RAND, N.C_ADAPT][k_], alpha=0.6 + 0.2 * k_)
    ax.set_xticks(range(3)); ax.set_xticklabels(["LL (A09)", "LL adaptive", "Multi-feature"])
    ax.set_ylabel("seizure time removed (%)"); ax.set_title("Responsive helmet stimulation: modelled benefit"); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(N.FIG / "N3b_responsive_bars.png"); plt.close(fig)
    np.savez(N.RES / "N3b_importance.npz", names=[i[0] for i in imp], vals=[i[1] for i in imp])
    print(f"done {time.time() - t0:.0f}s; inference {inf_ms:.2f} ms")


def BASE_S_IDX0():
    return 0


if __name__ == "__main__":
    main()
