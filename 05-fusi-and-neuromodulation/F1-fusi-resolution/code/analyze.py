"""python analyze.py <hf|lf> <view>   -> data/metrics_<grid>_<view>.csv + data/img_*.npz"""
import sys, csv, time
from beamform import *

gname, view = sys.argv[1], sys.argv[2]
G = GRIDS[gname]; dxm = G["dx_mm"]
S = dict(np.load(DATA / f"slice_{gname}_{view}.npz"))
row0 = int(S["row0"]); nx, ny = G["nx"], G["ny"]
ANG = np.linspace(-10, 10, 11)
rng = np.random.default_rng(1)

if gname == "hf" and view == "cad_temporal":
    CFGS = [dict(name="2.0MHz_CADv4", fc=2.0e6, bw=0.6, ap=32.0, pitch=0.25, width=0.25),
            dict(name="1.5MHz_ap32", fc=1.5e6, bw=0.6, ap=32.0, pitch=None, width=None),
            dict(name="2.5MHz_ap32", fc=2.5e6, bw=0.6, ap=32.0, pitch=None, width=None)]
    roi_lat, roi_ax, pxl, pxa = 8.0, 4.0, 0.05, 0.03
elif gname == "hf":
    AP = 25.0 if view == "temporal" else 40.0
    CFGS = [dict(name=f"{f/1e6:.1f}MHz_l2", fc=f, bw=0.6, ap=AP, pitch=None, width=None) for f in (1.0e6, 1.5e6, 2.5e6)]
    roi_lat, roi_ax, pxl, pxa = 8.0, 4.0, 0.05, 0.03
else:
    CFGS = [dict(name="0.5MHz_helmet", fc=0.5e6, bw=0.4, ap=116.0, pitch=10.5, width=10.0)]
    roi_lat, roi_ax, pxl, pxa = 40.0, 12.0, 0.2, 0.08
MC = [0.5, 0.5, 1.0, 1.0]   # skull-thickness error SD (mm) realisations for the echo-map model

scat = sorted({(float(np.load(p)["depth"]), float(np.load(p)["lat"]))
               for p in DATA.glob(f"rec_{gname}_{view}_skull_*.npz")})
scat = [s for s in scat if (DATA / f"rec_{gname}_{view}_noskull_d{s[0]:02.0f}_l{s[1]:+03.0f}.npz").exists()]
print(view, gname, "scatterers", scat, flush=True)

rois = []
for d, l in scat:
    zax = np.arange(d - roi_ax, d + roi_ax + 1e-9, pxa); xax = np.arange(l - roi_lat, l + roi_lat + 1e-9, pxl)
    ZZ, XX = np.meshgrid(zax, xax, indexing="ij")
    rc = np.stack([row0 + ZZ.ravel() / dxm, ny // 2 + XX.ravel() / dxm], 1)
    rois.append(dict(d=d, l=l, zax=zax, xax=xax, ZZ=ZZ, XX=XX, rc=rc))
allrc = np.concatenate([r["rc"] for r in rois])
split = np.cumsum([len(r["rc"]) for r in rois])[:-1]

# skull model speed map: true scalp + bone + gel, interior homogenised to brain (what a CT / echo map gives)
lab = S["label"]
c_true = S["c"].astype(float)
inner = np.isin(lab, [1, 2, 3, 6, 9])
c_model = c_true.copy(); c_model[inner & (c_true < 1700)] = 1546.0
# FMM source columns spanning all element positions
maxap = max(c["ap"] for c in CFGS)
step = 2 if gname == "hf" else 1
src_cols = np.arange(ny // 2 - int(maxap / 2 / dxm) - 3, ny // 2 + int(maxap / 2 / dxm) + 4, step).astype(float)
src_cols = src_cols[(src_cols >= 2) & (src_cols <= ny - 3)]
t1 = time.time()
TM = fmm_tables(c_model, dxm, row0, src_cols, allrc)
print("fmm %.0f s" % (time.time() - t1), flush=True)
src_mm = (src_cols - ny // 2) * dxm

def interp_tables(T, xc):
    out = np.empty((len(xc), T.shape[1]))
    for k, x in enumerate(xc):
        i = np.clip(np.searchsorted(src_mm, x) - 1, 0, len(src_mm) - 2)
        w = (x - src_mm[i]) / (src_mm[i + 1] - src_mm[i])
        out[k] = T[i] * (1 - w) + T[i + 1] * w
    return out

def naive_tables(xc, rc):
    z = (rc[:, 0] - row0) * dxm; x = (rc[:, 1] - ny // 2) * dxm
    return np.hypot(z[None, :] - 0.0, x[None, :] - xc[:, None]) * 1e-3 / C0

def thick_err(xc, sd, corr_mm=5.0):
    """per-element delay error from a smooth random bone-thickness error (mm)."""
    xs = np.arange(-80, 80.01, 0.1)
    e = rng.standard_normal(len(xs))
    e = gaussian_filter1d(e, corr_mm / 0.1)
    e = e / e.std() * sd
    eth = np.interp(xc, xs, e) * 1e-3
    return eth * (1 / 1546.0 - 1 / 2800.0)

rows = []
imgs = {}
for k, roi in enumerate(rois):
    sl = slice(0 if k == 0 else split[k - 1], split[k] if k < len(split) else None)
    Rsk = load_rec(gname, view, "skull", roi["d"], roi["l"])
    Rns = load_rec(gname, view, "noskull", roi["d"], roi["l"])
    for cfg in CFGS:
        xc, w, p = element_layout(cfg["fc"], cfg["ap"], cfg["pitch"], cfg["width"])
        Tn = naive_tables(xc, roi["rc"])
        Tm = interp_tables(TM[:, sl], xc)
        def tx_fn_factory(Ttab):
            def f(a_i):
                tau = tx_delays_pw(xc, np.deg2rad(ANG[a_i]))
                return (tau[:, None] + Ttab).min(0)
            return f
        # guide-star (Demene-style microbubble) delays: measured arrival per element minus geometric
        H, f, nfft, dt = channel_spectra(Rsk, xc, w, cfg["fc"], cfg["bw"])
        an = np.zeros_like(f); an[1:] = 2
        hj = np.abs(np.fft.ifft(np.concatenate([H * an, np.zeros((len(xc), nfft - len(f)))], 1), axis=1))
        hj = np.roll(hj, nfft // 4, axis=1)
        t_meas = (np.argmax(hj, 1) - nfft // 4) * dt
        t_geo = np.hypot(roi["d"], roi["l"] - xc) * 1e-3 / C0
        dl = t_meas - t_geo; dl = dl - np.median(dl)
        Tg = Tn + dl[:, None]
        methods = [("water", Rns, Tn, None), ("naive", Rsk, Tn, None), ("skullmap", Rsk, Tm, None),
                   ("guidestar", Rsk, Tg, None)]
        for mi, sd in enumerate(MC):
            de = thick_err(xc, sd)
            methods.append((f"skullmap_err{sd:.1f}_{mi}", Rsk, Tm + de[:, None], None))
        ref = None
        for mname, R, Tt, _ in methods:
            t1 = time.time()
            im = synth_and_beamform(R, xc, w, cfg["fc"], cfg["bw"], ANG, None, Tt, tx_fn_factory(Tt))
            E = np.abs(im).reshape(roi["ZZ"].shape)
            met = psf_metrics(E, roi["zax"], roi["xax"], roi["d"], roi["l"])
            if mname == "water": ref = met["peak"]
            met["gain_db_vs_water"] = 20 * np.log10(met["peak"] / ref)
            met.update(view=view, grid=gname, cfg=cfg["name"], fc_MHz=cfg["fc"] / 1e6, aperture_mm=cfg["ap"],
                       n_el=len(xc), pitch_mm=round(p, 3), depth_mm=roi["d"], lat_mm=roi["l"], method=mname)
            rows.append(met)
            if not mname.startswith("skullmap_err") or mname.endswith("_0") or mname.endswith("_2"):
                imgs[f"{cfg['name']}|{mname}|{roi['d']:.0f}|{roi['l']:.0f}"] = (E / ref).astype(np.float16)
            print(view, cfg["name"], roi["d"], roi["l"], mname,
                  "lat %.2f ax %.2f psl %.1f shift %.2f gain %.1f dB (%.0fs)" % (met["fwhm_lat"], met["fwhm_ax"], met["psl_db"],
                  met["shift_mm"], met["gain_db_vs_water"], time.time() - t1), flush=True)
    np.savez_compressed(DATA / f"img_{gname}_{view}.npz", **imgs,
                        **{f"axes|{r['d']:.0f}|{r['l']:.0f}": np.concatenate([[len(r['zax'])], r['zax'], r['xax']]) for r in rois})
    keys = ["view", "grid", "cfg", "fc_MHz", "aperture_mm", "n_el", "pitch_mm", "depth_mm", "lat_mm", "method",
            "fwhm_lat", "fwhm_ax", "psl_db", "shift_mm", "gain_db_vs_water", "z_pk", "x_pk"]
    with open(DATA / f"metrics_{gname}_{view}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys, extrasaction="ignore"); wr.writeheader()
        for r in rows: wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in keys})
