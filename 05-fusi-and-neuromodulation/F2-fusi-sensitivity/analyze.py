"""F2 analysis: IQ-sim grid -> per-image sensitivity; physics chain (depth, skull, frequency, contrast)
-> detection power, minimum detectable CBV change (MDC), time to detect; Monte Carlo; validation."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, glob, json
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out"; os.makedirs(OUT, exist_ok=True)
CVP_NOM = 0.04        # physiological per-image CBV fluctuation (Errico 2016: baseline fluctuations <5%)
Z_THR = 3.09          # p < 0.001 one-sided, per voxel
POWER_Z = 0.84        # 80% power
RHO = 0.3             # AR(1) of physiological noise between 1 s images


# ---------------------------------------------------------------- grid -> per-image z
def load_grid(tag):
    d = np.load(f"grid/{tag}.npz")
    out = d["out"].astype(np.float64)  # (TNR, BTR, img, 2, nc, roi)
    return d, out


def grid_metrics(out, x, cvp=CVP_NOM, split=True):
    """Return s, cv, z (TNR, BTR) with nc chosen on the first half of images, evaluated on the second half."""
    nimg = out.shape[2]
    h = nimg // 2 if split else 0
    def met(o):
        pd0, pd1 = o[:, :, :, 0], o[:, :, :, 1]                     # (T,B,img,nc,roi)
        s = np.mean((pd1 - pd0) / pd0, axis=(2, 4)) / x            # (T,B,nc)
        cv = np.mean(np.std(pd0, axis=2, ddof=1) / np.mean(pd0, axis=2), axis=-1)
        z = s / np.sqrt(cv**2 + (s * cvp) ** 2)
        return s, cv, z
    if split:
        _, _, ztr = met(out[:, :, :h])
        best = np.argmax(ztr, axis=-1)
        s, cv, z = met(out[:, :, h:])
    else:
        s, cv, z = met(out)
        best = np.argmax(z, axis=-1)
    take = lambda a: np.take_along_axis(a, best[..., None], -1)[..., 0]
    return take(s), take(cv), take(z), best


class Sens:
    """Interpolator: (TNR dB, BTR dB) -> s, cv for one (f0, prf)."""
    def __init__(self, tag):
        d, out = load_grid(tag)
        self.f0, self.prf, self.x = float(d["f0"]), float(d["prf"]), float(d["x"])
        self.TNR, self.BTR, self.NC = d["TNR"], d["BTR"], d["NC"]
        self.s, self.cv, self.z, self.best = grid_metrics(out, self.x)
        self.s = np.clip(self.s, 0, 1.2)
        self.i_s = RegularGridInterpolator((self.TNR, self.BTR), self.s, bounds_error=False, fill_value=None)
        self.i_cv = RegularGridInterpolator((self.TNR, self.BTR), np.log(self.cv), bounds_error=False, fill_value=None)

    def __call__(self, tnr, btr, cvp=CVP_NOM, n_avg=1.0):
        tnr, btr = np.broadcast_arrays(np.asarray(tnr, float), np.asarray(btr, float))
        # below TNR=0 the clutter is under the noise floor: keep blood-to-noise (TNR+BTR) and move along it
        btr = np.where(tnr < self.TNR[0], btr + (tnr - self.TNR[0]), btr)
        tnr = np.clip(tnr, self.TNR[0], self.TNR[-1])
        # off the bottom of the BTR grid: s and z scale ~ with blood-to-noise power; extrapolate in log
        extra = np.minimum(btr - self.BTR[0], 0.0)
        btr = np.clip(btr, self.BTR[0], self.BTR[-1])
        p = np.stack(np.broadcast_arrays(tnr, btr), -1)
        s = np.clip(self.i_s(p), 1e-4, 1.2) * 10 ** (extra / 10); cv = np.exp(self.i_cv(p)) / np.sqrt(n_avg)
        return s, cv, s / np.sqrt(cv**2 + (s * cvp) ** 2)


# ---------------------------------------------------------------- physics chain
NOM = dict(tnr0=65.0,          # dB, tissue echo-to-noise just under the probe, no attenuation (set so B-mode penetration ~200 lambda)
           a_brain=0.6, n_brain=1.3,   # dB/cm/MHz^n soft tissue/brain (Duck 1990; Goss 1978 range 0.5-0.8)
           a_skull=14.5, n_skull=1.1,  # dB/cm at 1 MHz, total attenuation of skull bone (Connor 2002 cortical 14.5; trabecular 26; Pinton 2012: 86% scattering)
           iface_db=1.4,               # dB intensity loss per tissue/bone interface (Z 1.6 vs 5.2 MRayl), 4 crossings two-way
           ab_sd_mm=0.5, n_patch=10.0,  # residual skull thickness error after aberration correction (Day 13: needs 0.5 mm)
           btr75=-42.0, dn=1.5,        # blood/tissue backscatter at 7.5 MHz in a cortical voxel; Rayleigh blood f^4 vs tissue f^~2.5
           G_mb=20.0,                  # dB, contrast gain of microbubbles on blood signal (Errico 2016: 9 dB at 15 MHz; clinical TCD 20-30 dB)
           cvp=0.04, cvp_mb=0.02)      # extra per-image fluctuation from bubble concentration drift (infusion)
DT_BONE = (1 / 1540 - 1 / 2800)       # s/m: travel-time difference per metre of bone thickness error


def tnr_btr(f, depth_mm, skull_mm, contrast, p=NOM, corrected=True):
    """depth_mm: soft-tissue path (scalp + brain) in mm; skull_mm: bone thickness on the path."""
    soft = depth_mm / 10.0
    loss1 = p["a_brain"] * f ** p["n_brain"] * soft + p["a_skull"] * f ** p["n_skull"] * skull_mm / 10.0
    loss1 += 2 * p["iface_db"] * (skull_mm > 0)
    sd = p["ab_sd_mm"] if corrected else p.get("ab_sd_unc", 1.0)
    phi = 2 * np.pi * f * 1e6 * sd * 1e-3 * DT_BONE * (skull_mm > 0)
    st = np.exp(-phi**2)
    ab = -10 * np.log10(st + (1 - st) / p["n_patch"])   # coherent (Strehl) loss per pass, floored at the incoherent level 1/N_patch
    tnr = p["tnr0"] - 2 * (loss1 + ab)
    btr = p["btr75"] + p["dn"] * 10 * np.log10(f / 7.5) + (p["G_mb"] if contrast else 0.0)
    return tnr, btr


def hrf(t):
    from scipy.stats import gamma
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0       # canonical double gamma (Glover 1999); fUS HRF peaks ~3-5 s (Aydin 2020)
    return h / h.max()


def design(period_s=40.0, session_s=600.0, dt=1.0):
    t = np.arange(0, session_s, dt)
    box = ((t % period_s) < period_s / 2).astype(float)
    r = np.convolve(box, hrf(np.arange(0, 30, dt)))[: len(t)]
    r /= r.max()
    return t, r


def t_expected(x, z_img, n_img, var_r, rho=RHO):
    return x * z_img * np.sqrt(n_img * var_r) * np.sqrt((1 - rho) / (1 + rho))


T_DES, R_DES = design()
VAR_R = np.var(R_DES)


def mdc(z_img, session_s=600.0, dt=1.0):
    n = session_s / dt
    return (Z_THR + POWER_Z) / (z_img * np.sqrt(n * VAR_R) * np.sqrt((1 - RHO) / (1 + RHO)))


def time_to_detect(x, z_img, dt=1.0):
    n = ((Z_THR + POWER_Z) / (x * z_img * np.sqrt(VAR_R) * np.sqrt((1 - RHO) / (1 + RHO)))) ** 2
    return n * dt


def p_detect(x, z_img, session_s=600.0, dt=1.0):
    return norm.cdf(t_expected(x, z_img, session_s / dt, VAR_R) - Z_THR)
