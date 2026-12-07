"""Synthesize plane-wave compound imaging from reciprocity recordings and beamform with/without skull correction."""
from f1_common import *
import skfmm
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d

C0 = 1540.0

def load_rec(gname, view, kind, depth, lat=0.0):
    return dict(np.load(DATA / f"rec_{gname}_{view}_{kind}_d{depth:02.0f}_l{lat:+03.0f}.npz"))


def element_layout(fc, aperture_mm, pitch_mm=None, width_mm=None):
    lam = C0 / fc * 1e3
    p = pitch_mm if pitch_mm else lam / 2
    w = width_mm if width_mm else p
    n = int(np.floor(aperture_mm / p))
    xc = (np.arange(n) - (n - 1) / 2) * p
    return xc, w, p


def channel_spectra(R, xc_mm, w_mm, fc, bw):
    """R: dict from load_rec. Returns complex one-way spectra per element (filtered to band, deconvolved),
    freq axis, and length used."""
    rec = R["rec"]; dt = float(R["dt"]); dx = float(R["dx_mm"])
    nt, ny = rec.shape
    cols_mm = (np.arange(ny) - ny // 2) * dx
    # element = average over its face
    E = np.zeros((len(xc_mm), nt), np.float64)
    for j, x in enumerate(xc_mm):
        m = np.abs(cols_mm - x) <= w_mm / 2 + 1e-9
        if not m.any():
            m = np.argmin(np.abs(cols_mm - x))
        E[j] = rec[:, m].reshape(nt, -1).mean(1)
    nfft = int(2 ** np.ceil(np.log2(2.2 * nt)))
    f = np.fft.rfftfreq(nfft, dt)
    t = np.arange(nt) * dt
    s, _ = src_pulse(t, float(R["fpk"]))
    S = np.fft.rfft(s, nfft)
    # two-way spectrum P^2 Gaussian with -6 dB fractional bandwidth bw -> one-way P = sqrt
    sig2 = bw * fc / (2 * np.sqrt(2 * np.log(2)))     # Gaussian sigma (Hz) of the two-way amplitude spectrum, FWHM(-6dB)=bw*fc
    P2 = np.exp(-(f - fc) ** 2 / (2 * sig2 ** 2))
    P = np.sqrt(P2)
    eps = 1e-3 * np.abs(S).max()
    H = np.fft.rfft(E, nfft, axis=1) * (P * np.conj(S) / (np.abs(S) ** 2 + eps ** 2))[None, :]
    return H, f, nfft, dt


def tx_delays_pw(xc_mm, theta):
    tau = xc_mm * 1e-3 * np.sin(theta) / C0
    return tau - tau.min()


def synth_and_beamform(R, xc_mm, w_mm, fc, bw, angles_deg, roi, Trx, Ttx_fn, tx_tau_fn=None):
    """roi: (zz, xx) mm arrays of pixel coordinates (depth from array row, lateral).
    Trx: (n_el, npix) receive travel times (s). Ttx_fn(theta_idx) -> (npix,) transmit arrival time (s).
    Returns complex compounded image (npix,)."""
    H, f, nfft, dt = channel_spectra(R, xc_mm, w_mm, fc, bw)
    an = np.zeros_like(f); an[1:] = 2.0      # analytic signal
    img = np.zeros(Trx.shape[1], complex)
    for a_i, th in enumerate(np.deg2rad(angles_deg)):
        tau = tx_tau_fn(th) if tx_tau_fn else tx_delays_pw(xc_mm, th)
        T = (H * np.exp(-2j * np.pi * f[None, :] * tau[:, None])).sum(0)          # transmitted field at scatterer
        ch = np.fft.ifft(np.concatenate([(H * T[None, :] * an[None, :]), np.zeros((H.shape[0], nfft - len(f)), complex)], 1), axis=1)
        # ch: (n_el, nfft) analytic channel data; acausal parts wrap to end -> treat as negative times
        ttx = Ttx_fn(a_i)
        tot = (ttx[None, :] + Trx) / dt                      # sample index
        tot = np.where(tot < 0, tot + nfft, tot)
        i0 = np.floor(tot).astype(int); fr = tot - i0
        i0 = np.clip(i0, 0, nfft - 2)
        rows = np.arange(H.shape[0])[:, None]
        v = ch[rows, i0] * (1 - fr) + ch[rows, i0 + 1] * fr
        # demodulation-free coherent sum (RF analytic already carries phase)
        img += v.sum(0)
    return img


def fmm_tables(speed, dx_mm, row0, src_cols, pts_rc):
    """Travel time (s) from array row positions (columns, fractional ok) to pixel points pts_rc (row,col float)."""
    nx, ny = speed.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    out = np.zeros((len(src_cols), pts_rc.shape[0]))
    for k, cc in enumerate(src_cols):
        phi = np.hypot(X - row0, Y - cc) - 1.5
        T = skfmm.travel_time(phi, speed, dx=dx_mm * 1e-3, order=2)
        T = np.asarray(T) + 1.5 * dx_mm * 1e-3 / speed[row0, int(round(cc))]
        itp = RegularGridInterpolator((np.arange(nx), np.arange(ny)), T, bounds_error=False, fill_value=None)
        out[k] = itp(pts_rc)
    return out


def psf_metrics(E, zax, xax, z_true, x_true):
    """E: envelope (nz, nx). FWHM axial/lateral (mm), peak side-lobe (dB), shift (mm)."""
    i, j = np.unravel_index(np.argmax(E), E.shape)
    pk = E[i, j]
    def fwhm(prof, ax, k):
        h = pk / 2
        l = k
        while l > 0 and prof[l] >= h: l -= 1
        r = k
        while r < len(prof) - 1 and prof[r] >= h: r += 1
        if prof[l] >= h or prof[r] >= h:
            return np.nan
        xl = ax[l] + (h - prof[l]) / (prof[l + 1] - prof[l]) * (ax[l + 1] - ax[l])
        xr = ax[r - 1] + (prof[r - 1] - h) / (prof[r - 1] - prof[r]) * (ax[r] - ax[r - 1])
        return xr - xl
    fl = fwhm(E[i, :], xax, j)
    fa = fwhm(E[:, j], zax, i)
    # main lobe: ellipse of 1.5x FWHM around peak
    ZZ, XX = np.meshgrid(zax, xax, indexing="ij")
    a_ = 1.5 * (fa if np.isfinite(fa) else 2.0); b_ = 1.5 * (fl if np.isfinite(fl) else 2.0)
    main = ((ZZ - zax[i]) / a_) ** 2 + ((XX - xax[j]) / b_) ** 2 <= 1
    psl = 20 * np.log10(E[~main].max() / pk) if (~main).any() else np.nan
    shift = np.hypot(zax[i] - z_true, xax[j] - x_true)
    return dict(fwhm_ax=fa, fwhm_lat=fl, psl_db=psl, shift_mm=shift, peak=pk,
                z_pk=zax[i], x_pk=xax[j])
