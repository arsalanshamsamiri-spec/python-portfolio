"""Full-matrix (total focusing) imaging with the 31 helmet elements in the coronal slice: upper bound for any transmit scheme."""
import csv, time
from helmet_common import *
from beamform import psf_metrics, fmm_tables, C0
from scipy.ndimage import gaussian_filter1d
rng = np.random.default_rng(2)
S = dict(np.load(DATA / "helm_slice.npz"))
faces, cen = element_faces()
lab = S["label"]; c_model = S["c"].astype(float)
c_model[np.isin(lab, [1, 2, 3, 6, 9]) & (c_model < 1700)] = 1546.0
fc, bw = 0.5e6, 0.4
keys = [k for k in SCAT_H if (DATA / f"helm_skull_{k}.npz").exists() and (DATA / f"helm_noskull_{k}.npz").exists()]
rois = []
for k in keys:
    xs, zs = SCAT_H[k]
    zax = np.arange(zs - 15, zs + 15.001, 0.1); xax = np.arange(xs - 30, xs + 30.001, 0.25)
    ZZ, XX = np.meshgrid(zax, xax, indexing="ij")
    r, c = rc_of(XX.ravel(), ZZ.ravel())
    rois.append(dict(k=k, xs=xs, zs=zs, zax=zax, xax=xax, ZZ=ZZ, XX=XX, rc=np.stack([r, c], 1)))
allrc = np.concatenate([r["rc"] for r in rois]); split = np.cumsum([len(r["rc"]) for r in rois])
er, ec = rc_of(cen[:, 0], cen[:, 1])
# FMM from each element centre (one source per element)
import skfmm
from scipy.interpolate import RegularGridInterpolator
X, Y = np.meshgrid(np.arange(NXH), np.arange(NYH), indexing="ij")
TM = np.zeros((len(cen), len(allrc)))
t1 = time.time()
for i in range(len(cen)):
    phi = np.hypot(X - er[i], Y - ec[i]) - 1.5
    T = np.asarray(skfmm.travel_time(phi, c_model, dx=DXH * 1e-3, order=2)) + 1.5 * DXH * 1e-3 / 1500
    TM[i] = RegularGridInterpolator((np.arange(NXH), np.arange(NYH)), T, bounds_error=False, fill_value=None)(allrc)
print("fmm %.0f s" % (time.time() - t1), flush=True)

def spectra(fn):
    R = np.load(fn); E = R["E"].astype(float); dt = float(R["dt"]); nt = E.shape[1]
    nfft = int(2 ** np.ceil(np.log2(2.2 * nt))); f = np.fft.rfftfreq(nfft, dt)
    from f1_common import src_pulse
    s, _ = src_pulse(np.arange(nt) * dt, 0.5e6); Sf = np.fft.rfft(s, nfft)
    sig2 = bw * fc / (2 * np.sqrt(2 * np.log(2))); P = np.sqrt(np.exp(-(f - fc) ** 2 / (2 * sig2 ** 2)))
    eps = 1e-3 * np.abs(Sf).max()
    H = np.fft.rfft(E, nfft, axis=1) * (P * np.conj(Sf) / (np.abs(Sf) ** 2 + eps ** 2))[None]
    return H, f, nfft, dt

def tfm(H, f, nfft, dt, T):
    an = np.zeros_like(f); an[1:] = 2
    n = H.shape[0]; img = np.zeros(T.shape[1], complex)
    for i in range(n):
        ch = np.fft.ifft(np.concatenate([H[i][None] * H * an[None], np.zeros((n, nfft - len(f)))], 1), axis=1)
        tot = (T[i][None] + T) / dt
        tot = np.where(tot < 0, tot + nfft, tot)
        i0 = np.clip(np.floor(tot).astype(int), 0, nfft - 2); fr = tot - np.floor(tot)
        rows = np.arange(n)[:, None]
        img += (ch[rows, i0] * (1 - fr) + ch[rows, i0 + 1] * fr).sum(0)
    return img

rows = []; imgs = {}
for k, roi in enumerate(rois):
    sl = slice(0 if k == 0 else split[k - 1], split[k])
    Tn = np.hypot(roi["XX"].ravel()[None] - cen[:, 0:1], roi["ZZ"].ravel()[None] - cen[:, 1:2]) * 1e-3 / C0
    Tm = TM[:, sl]
    Hs = spectra(DATA / f"helm_skull_{roi['k']}.npz"); Hn = spectra(DATA / f"helm_noskull_{roi['k']}.npz")
    # guide star delays
    H, f, nfft, dt = Hs; an = np.zeros_like(f); an[1:] = 2
    hj = np.abs(np.fft.ifft(np.concatenate([H * an, np.zeros((H.shape[0], nfft - len(f)))], 1), axis=1))
    hj = np.roll(hj, nfft // 4, 1); tm = (np.argmax(hj, 1) - nfft // 4) * dt
    tg = np.hypot(roi["xs"] - cen[:, 0], roi["zs"] - cen[:, 1]) * 1e-3 / C0
    dl = tm - tg; dl -= np.median(dl)
    meths = [("water", Hn, Tn), ("naive", Hs, Tn), ("skullmap", Hs, Tm), ("guidestar", Hs, Tn + dl[:, None])]
    for mi, sd in enumerate([0.5, 0.5, 1.0, 1.0]):
        e = gaussian_filter1d(rng.standard_normal(len(cen)), 0.5); e = e / e.std() * sd * 1e-3 * (1 / 1546 - 1 / 2800)
        meths.append((f"skullmap_err{sd:.1f}_{mi}", Hs, Tm + e[:, None]))
    ref = None
    for name, HH, T in meths:
        im = tfm(*HH, T); E = np.abs(im).reshape(roi["ZZ"].shape)
        m = psf_metrics(E, roi["zax"], roi["xax"], roi["zs"], roi["xs"])
        if name == "water": ref = m["peak"]
        m["gain_db_vs_water"] = 20 * np.log10(m["peak"] / ref)
        m.update(view="helmet_coronal", grid="helmet", cfg="0.5MHz_helmet_TFM", fc_MHz=0.5, aperture_mm=RH * 2 * np.sin(np.deg2rad(75)),
                 n_el=len(cen), pitch_mm=10.5, depth_mm=roi["k"], lat_mm=roi["xs"], method=name)
        rows.append(m)
        imgs[f"helm|{name}|{roi['k']}"] = (E / ref).astype(np.float16)
        print(roi["k"], name, "lat %.2f ax %.2f psl %.1f shift %.2f gain %.1f" % (m["fwhm_lat"], m["fwhm_ax"], m["psl_db"], m["shift_mm"], m["gain_db_vs_water"]), flush=True)
np.savez_compressed(DATA / "img_helmet.npz", **imgs, **{f"axes|{r['k']}": np.concatenate([[len(r['zax'])], r['zax'], r['xax']]) for r in rois})
keys_ = ["view", "grid", "cfg", "fc_MHz", "aperture_mm", "n_el", "pitch_mm", "depth_mm", "lat_mm", "method", "fwhm_lat", "fwhm_ax", "psl_db", "shift_mm", "gain_db_vs_water"]
with open(DATA / "metrics_helmet.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys_, extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in keys_})
