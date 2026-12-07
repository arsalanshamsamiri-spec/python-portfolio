"""fUSI sensitivity budget + field-of-view maps on ernie.
Doppler SNR of blood in a voxel, relative to a reference that is known to work in a human:
  Rabut et al. 2024 (Sci Transl Med): 7.5 MHz, 128-el linear array, 2 mm PMMA window, fUSI worked at 3-5 cm depth.
SNR(f,z) = SNR_ref + (L_ref - L) + 40log10(f/f_ref)  [Rayleigh blood backscatter, Shung 2006]
           + 10log10(V/V_ref) [diffuse scatter: power ~ resolution-cell volume] + 10log10(N_el/128) [receive channels]
           + G_mb (microbubbles) ; MI-limited p^2 ~ f and noise bandwidth ~ f cancel.
L = 2*a_brain*f*z_brain + skull two-way loss (k-Wave, after correction) ; L_ref = 2*0.6*7.5*4 + 2 dB (PMMA, Rabut) = 38 dB.
Usable if SNR >= 6 dB (assumed threshold for few-% CBV changes with block averaging)."""
import csv, json
from f1_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

F_REF, Z_REF, L_REF = 7.5, 4.0, 2 * 0.6 * 7.5 * 4.0 + 2.0
V_REF = 0.2 * 0.2 * 0.6        # mm^3 (200 um in-plane, ~600 um elevation, assumed)
THRESH = 6.0

def snr_db(f, z_cm, skull_db, vol_mm3, n_el, snr_ref, a_brain, g_mb=0.0):
    L = 2 * a_brain * f * z_cm + skull_db
    return snr_ref + (L_REF - L) + 40 * np.log10(f / F_REF) + 10 * np.log10(vol_mm3 / V_REF) + 10 * np.log10(n_el / 128) + g_mb


def load_metrics():
    rows = []
    for fn in ["metrics_hf_temporal.csv", "metrics_hf_occipital.csv", "metrics_helmet.csv", "metrics_hf_cad_temporal.csv"]:
        p = DATA / fn
        if p.exists():
            rows += list(csv.DictReader(open(p)))
    for r in rows:
        for k in ["fc_MHz", "aperture_mm", "n_el", "pitch_mm", "fwhm_lat", "fwhm_ax", "psl_db", "shift_mm", "gain_db_vs_water"]:
            r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    return rows

BONE_MM = {"temporal": 2.1, "occipital": 7.9}
SOFT_MM = {"temporal": 9.9, "occipital": 7.0}

def fits(rows):
    """per frequency: skull two-way loss model loss = a + b*bone_mm (skull-map corrected, median over depths);
    lateral FWHM = k * lambda * z / A (skull-map corrected, temporal); axial FWHM median."""
    out = {}
    for f in (1.0, 1.5, 2.5):
        L = {}
        for v in ("temporal", "occipital"):
            g = [-r["gain_db_vs_water"] for r in rows if r["view"] == v and r["fc_MHz"] == f and r["method"] == "skullmap"]
            if g: L[v] = float(np.median(g))
        if len(L) == 2:
            b = (L["occipital"] - L["temporal"]) / (BONE_MM["occipital"] - BONE_MM["temporal"])
            a = L["temporal"] - b * BONE_MM["temporal"]
        else:
            b = L["temporal"] / BONE_MM["temporal"]; a = 0.0
        lam = 1.54 / f
        ks = [r["fwhm_lat"] / (lam * float(r["depth_mm"]) / r["aperture_mm"]) for r in rows
              if r["view"] == "temporal" and r["fc_MHz"] == f and r["method"] == "skullmap" and np.isfinite(r["fwhm_lat"])]
        ax = [r["fwhm_ax"] for r in rows if r["view"] == "temporal" and r["fc_MHz"] == f and r["method"] == "skullmap"]
        out[f] = dict(a=a, b=b, L=L, k_lat=float(np.median(ks)), ax=float(np.nanmedian(ax)))
    return out

AP_MM = 25.0
N_CH = 1024           # 1024-channel scanner driving a multiplexed 2D matrix (as in 3D fUS / 3D ULM work, e.g. Rabut 2019, Heiles 2019)

ANCHOR = dict(f=2.5, z_cm=5.0, bone=2.1, n_ch=128)   # Vienneau et al. 2026: contrast-free transcranial fUSI only marginal

def rel_db(f, z_cm, bone_mm, lat_mm, ax_mm, fit, mc, n_ch):
    skull = (fit["a"] + fit["b"] * bone_mm) * mc["skull_scale"]
    slow = mc["slow_k"] * 10 * np.log10(F_REF / f)   # slow-flow loss: Doppler shift ~ f (assumed 0..1 x 10log10(7.5/f))
    vol = lat_mm ** 2 * ax_mm
    return (-(2 * mc["a_brain"] * f * z_cm + skull) + 40 * np.log10(f / F_REF) + 10 * np.log10(vol / V_REF)
            + 10 * np.log10(n_ch / 128) - slow)

def snr_rabut(f, z_cm, bone_mm, lat_mm, ax_mm, fit, mc, n_ch=N_CH):
    """physics-only budget anchored to Rabut 2024 (open window, 7.5 MHz, 4 cm): SNR_ref + rel - rel_ref"""
    return mc["snr_ref"] + rel_db(f, z_cm, bone_mm, lat_mm, ax_mm, fit, mc, n_ch) + L_REF

FITS_GLOBAL = {}

def snr_mc(f, z_cm, bone_mm, lat_mm, ax_mm, fit, mc, mb=False, n_ch=N_CH, code=False):
    """Empirically anchored budget: relative physics model, absolute level set so that a 2.5 MHz, 128-channel probe on the
    temporal window at 50 mm without contrast sits at the usable threshold only WITH coded excitation (+g_code dB),
    i.e. 'marginal', as reported by Vienneau et al. 2026 (13 adults, global breath-hold CBV only)."""
    fa = FITS_GLOBAL[2.5]
    relA = rel_db(2.5, ANCHOR["z_cm"], ANCHOR["bone"], fa["k_lat"] * 1.54 / 2.5 * 50 / AP_MM, fa["ax"], fa, mc, ANCHOR["n_ch"])
    s = rel_db(f, z_cm, bone_mm, lat_mm, ax_mm, fit, mc, n_ch) - relA + THRESH - mc["g_code"] + mc["resid"]
    return s + (mc["g_mb"] if mb else 0.0) + (mc["g_code"] if code else 0.0)

def mc_samples(n=2000, seed=0):
    r = np.random.default_rng(seed)
    return dict(snr_ref=r.uniform(10, 25, n), a_brain=r.uniform(0.5, 0.8, n), skull_scale=r.uniform(0.8, 1.6, n),
                g_mb=r.uniform(10, 25, n), slow_k=r.uniform(0, 1, n), g_code=r.uniform(6, 12, n), resid=r.uniform(-5, 5, n))

def depth_curves(fitd, mc):
    res = []
    zs = np.arange(10, 141, 5.0)
    for f, fit in fitd.items():
        lam = 1.54 / f
        for win, bone in [("temporal window (2 mm bone)", 2.1), ("thick bone (8 mm, occipital)", 7.9)]:
            for mb, code in ((False, False), (False, True), (True, False)):
                q = []
                for z in zs:
                    lat = fit["k_lat"] * lam * z / AP_MM
                    s = snr_mc(f, z / 10, bone, lat, fit["ax"], fit, mc, mb, code=code)
                    q.append(np.percentile(s, [10, 50, 90]))
                q = np.array(q)
                use = zs[q[:, 1] >= THRESH]
                res.append(dict(f=f, win=win, mb=mb, code=code, zs=zs, q=q, zmax=float(use.max()) if len(use) else 0.0,
                                zmax_lo=float(zs[q[:, 0] >= THRESH].max()) if (q[:, 0] >= THRESH).any() else 0.0,
                                zmax_hi=float(zs[q[:, 2] >= THRESH].max()) if (q[:, 2] >= THRESH).any() else 0.0))
    return res

def fov_map(fit, f, mc, mb, zw=-3.0, probes=(((-76.7, 12.0), (1, 0)), ((80.3, 12.0), (-1, 0))), sector=40.0, ap=AP_MM, n_ch=N_CH, code=False):
    lab = load_ernie(); k = int(round(zw - OFF[2])); S = lab[:, :, k]
    nx, ny = S.shape
    xw = np.arange(nx) + OFF[0]; yw = np.arange(ny) + OFF[1]
    best = np.full(S.shape, -np.inf); P = np.zeros(S.shape)
    brain = np.isin(S, [1, 2, 3, 9])
    ii, jj = np.nonzero(brain)
    lam = 1.54 / f
    small = {kk: v[None, :400] for kk, v in mc.items()}
    for (px, py), (ux, uy) in probes:
        dxv = xw[ii] - px; dyv = yw[jj] - py
        d = np.hypot(dxv, dyv); cos = (dxv * ux + dyv * uy) / d
        ok = cos >= np.cos(np.deg2rad(sector))
        # bone and soft tissue along each ray (0.5 mm steps)
        steps = np.arange(0, 40, 0.5)
        bone = np.zeros(len(ii)); soft = np.zeros(len(ii))
        for s in steps:
            xs = px + dxv / d * s - OFF[0]; ys = py + dyv / d * s - OFF[1]
            lv = S[np.clip(np.round(xs).astype(int), 0, nx - 1), np.clip(np.round(ys).astype(int), 0, ny - 1)]
            bone += np.isin(lv, BONE) * 0.5; soft += np.isin(lv, [5, 10]) * 0.5
        zb = np.clip(d - bone - soft, 1, None)
        lat = fit["k_lat"] * lam * d / (ap * np.clip(cos, 0.3, 1))
        sn = snr_mc(f, zb[:, None] / 10, bone[:, None], lat[:, None], fit["ax"], fit, small, mb, n_ch=n_ch, code=code)
        med = np.median(sn, 1); pu = (sn >= THRESH).mean(1)
        med[~ok] = -np.inf; pu[~ok] = 0
        upd = med > best[ii, jj]
        best[ii[upd], jj[upd]] = med[upd]; P[ii, jj] = np.maximum(P[ii, jj], pu)
    return S, xw, yw, best, P

def fit_at(fitd, f):
    return {k: float(np.interp(f, [1.0, 1.5, 2.5], [fitd[1.0][k], fitd[1.5][k], fitd[2.5][k]])) for k in ("a", "b", "k_lat", "ax")}
