"""F2: IQ-level ultrafast power-Doppler simulator (beamformed-image domain).

Model (all lengths in wavelengths of the imaging frequency f0):
  - beamformed analytic image = PSF * scatterers, PSF = Gaussian envelope x exp(j 2 k0 z)
    (axial FWHM ~1 lambda = ~2-cycle pulse, lateral FWHM ~1.2 lambda = F#~1 compounded plane waves)
  - tissue: static complex speckle, moved rigidly (cardiac pulsation, breathing, head drift),
    plus a depth-dependent axial strain term and elevational decorrelation (out-of-plane drift)
    -> clutter is strong, slow, and not exactly rank-1
  - blood: 7 vessel families (stripes, one flow direction each) with scatterers flowing at
    1..25 mm/s through stationary vessel masks; new scatterers every image
  - noise: white complex Gaussian, band-limited by the same PSF spectrum
  - SVD clutter filter (Demene et al. 2015): Casorati matrix, remove the first nc singular vectors.
    Power Doppler for many nc is computed from one eigendecomposition.
Returns tissue/blood/noise images separately so baseline and activated ensembles can be
computed with the SAME random draws (paired), making the sensitivity estimate precise.
"""
import numpy as np
import scipy.fft as sfft

C = 1540.0  # m/s

NX, NZ = 64, 96            # pixels: lateral, axial
DXL, DZL = 0.25, 0.125     # pixel pitch in wavelengths (lateral, axial)
ROI_X, ROI_Z = 8, 16       # 2 x 2 wavelength "voxels" -> 8 x 6 = 48 ROIs
NC_LIST = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120])

# blood families: speed (mm/s), relative power weight. capillaries/venules dominate volume
FAM_V = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 25.0])
FAM_W = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5])

MOTION_NOMINAL = dict(card_amp_um=50.0, card_hz=1.2, resp_amp_um=30.0, resp_hz=0.25,
                      drift_sd_mm_s=0.2, strain=0.2, lat_frac=0.5)


def _kgrid():
    kx = sfft.fftfreq(NX, d=DXL)  # cycles per wavelength
    kz = sfft.fftfreq(NZ, d=DZL)
    KZ, KX = np.meshgrid(kz, kx, indexing="ij")
    return KX, KZ


KX, KZ = _kgrid()
# PSF spectrum: envelope FWHM -> Gaussian sigma; centred at kz = 2 cycles/lambda (2 k0)
_sig_z = 1.0 / 2.355
_sig_x = 1.2 / 2.355
H = np.exp(-2 * np.pi**2 * (_sig_x**2 * KX**2 + _sig_z**2 * (KZ - 2.0) ** 2)).astype(np.complex64)
H /= np.sqrt(np.mean(np.abs(H) ** 2))
ZPIX = (np.arange(NZ) * DZL)[:, None]  # wavelengths


def _cn(rng, shape, scale=1.0):
    return ((rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * (scale / np.sqrt(2))).astype(np.complex64)


def family_masks(rng, p=0.25):
    """Stationary vessel masks: stripes of width ~lambda/4 along a random direction per family."""
    masks, dirs = [], []
    zz, xx = np.meshgrid(np.arange(NZ) * DZL, np.arange(NX) * DXL, indexing="ij")
    for _ in FAM_V:
        th = rng.uniform(0, np.pi)
        s = -xx * np.sin(th) + zz * np.cos(th)
        bins = np.floor((s - s.min()) / 0.25).astype(int)
        g = rng.random(bins.max() + 1) < p
        masks.append(g[bins].astype(np.float32))
        dirs.append((np.cos(th), np.sin(th)))  # (ux, uz) flow direction along stripe
    return np.array(masks), np.array(dirs)


def simulate_ensemble(rng, f0_mhz, tnr_db, btr_db, prf=500.0, nt=200, motion=None, masks=None,
                      tissue_spec=None, act_map=None):
    """Return tissue, blood, noise analytic images, each (nt, NZ, NX) complex64.
    tnr_db: tissue power / noise power per pixel. btr_db: blood power / tissue power per pixel
    (blood power averaged over the patch, before any activation).
    act_map: optional (NZ,NX) amplitude multiplier on blood scatterers (sqrt(1+x) inside activated area)."""
    m = dict(MOTION_NOMINAL)
    if motion:
        m.update(motion)
    lam_mm = C / (f0_mhz * 1e6) * 1e3
    t = np.arange(nt) / prf
    t0 = rng.uniform(0, 10)
    tt = t + t0
    # ---- tissue motion (mm -> wavelengths)
    vd = rng.normal(0, m["drift_sd_mm_s"], 3)
    uz = (m["card_amp_um"] * 1e-3 * np.sin(2 * np.pi * m["card_hz"] * tt + rng.uniform(0, 2 * np.pi))
          + m["resp_amp_um"] * 1e-3 * np.sin(2 * np.pi * m["resp_hz"] * tt + rng.uniform(0, 2 * np.pi))
          + vd[0] * t) / lam_mm
    ux = m["lat_frac"] * (m["card_amp_um"] * 1e-3 * np.sin(2 * np.pi * m["card_hz"] * tt + rng.uniform(0, 2 * np.pi))
                          + vd[1] * t) / lam_mm
    ue = (vd[2] * t) / lam_mm  # out of plane (elevation)
    if tissue_spec is None:
        tissue_spec = (sfft.fft2(_cn(rng, (NZ, NX))), sfft.fft2(_cn(rng, (NZ, NX))))
    F1, F2 = tissue_spec
    ph = np.exp(-2j * np.pi * (KX[None] * ux[:, None, None] + KZ[None] * uz[:, None, None])).astype(np.complex64)
    T = sfft.ifft2(F1[None] * H[None] * ph, axes=(1, 2), workers=1)
    # elevational decorrelation: elevation PSF ~ 2 lambda FWHM
    rho = np.exp(-(ue / 1.2) ** 2 * 2.77 / 4).astype(np.float32)
    T2 = sfft.ifft2(F2[None] * H[None] * ph, axes=(1, 2), workers=1)
    T = rho[:, None, None] * T + np.sqrt(1 - rho**2)[:, None, None] * T2
    # depth-dependent axial strain (pulsation amplitude varies with depth)
    T *= np.exp(1j * 4 * np.pi * m["strain"] * (ZPIX[None] / ZPIX.max() - 0.5) * uz[:, None, None]).astype(np.complex64)
    pT = np.mean(np.abs(T[0]) ** 2)
    T /= np.sqrt(pT)
    # ---- blood
    if masks is None:
        masks, dirs = family_masks(rng)
    else:
        masks, dirs = masks
    S = np.zeros((nt, NZ, NX), np.complex64)
    for k, v in enumerate(FAM_V):
        sgn = rng.choice([-1, 1])
        dx = sgn * v * dirs[k][0] * t / lam_mm
        dz = sgn * v * dirs[k][1] * t / lam_mm
        sc = sfft.fft2(_cn(rng, (NZ, NX), np.sqrt(FAM_W[k])))
        shifted = sfft.ifft2(sc[None] * np.exp(-2j * np.pi * (KX[None] * dx[:, None, None] + KZ[None] * dz[:, None, None])).astype(np.complex64), axes=(1, 2), workers=1)
        S += shifted * masks[k][None]
    if act_map is not None:
        S *= act_map[None].astype(np.complex64)
    B = sfft.ifft2(sfft.fft2(S, axes=(1, 2), workers=1) * H[None], axes=(1, 2), workers=1)
    norm_b = np.sum(FAM_W * masks.mean(axis=(1, 2)))  # expected blood power per pixel (unit scatterers)
    B *= np.sqrt(10 ** (btr_db / 10) / norm_b).astype(np.float32)
    # ---- noise (band-limited by PSF spectrum), power = 1/TNR
    N = sfft.ifft2(sfft.fft2(_cn(rng, (nt, NZ, NX)), axes=(1, 2), workers=1) * H[None], axes=(1, 2), workers=1)
    N *= np.float32(np.sqrt(10 ** (-tnr_db / 10)))
    return T.astype(np.complex64), B.astype(np.complex64), N.astype(np.complex64)


def svd_pd(M, nc_list=NC_LIST, return_filtered_nc=None):
    """M: (nt, NZ, NX). Returns PD maps (len(nc_list), NZ, NX) for each cutoff, plus singular values.
    PD_nc(p) = (||M_p||^2 - sum_{i<nc} |M_p v_i|^2)/nt  (Demene 2015 SVD filter)."""
    nt = M.shape[0]
    Cas = M.reshape(nt, -1).T.astype(np.complex64)  # (npix, nt)
    G = (Cas.conj().T @ Cas).astype(np.complex128)
    w, V = np.linalg.eigh(G)
    idx = np.argsort(w)[::-1]
    w, V = w[idx], V[:, idx]
    V = V.astype(np.complex64)
    P = Cas @ V  # (npix, nt) projections = U * sigma
    E = np.abs(P) ** 2
    tot = np.sum(np.abs(Cas) ** 2, axis=1)
    cum = np.cumsum(E, axis=1)
    out = []
    for nc in nc_list:
        out.append((tot - cum[:, nc - 1]) / nt)
    pd = np.array(out).reshape(len(nc_list), NZ, NX)
    filt = None
    if return_filtered_nc is not None:
        nc = return_filtered_nc
        filt = (Cas - P[:, :nc] @ V[:, :nc].conj().T).T.reshape(M.shape)
    return pd, np.sqrt(np.maximum(w, 0)), V, filt


def roi_mean(pd):
    """pd (..., NZ, NX) -> (..., 48) ROI means."""
    s = pd.shape[:-2]
    r = pd.reshape(*s, NZ // ROI_Z, ROI_Z, NX // ROI_X, ROI_X).mean(axis=(-3, -1))
    return r.reshape(*s, -1)
