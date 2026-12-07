"""Ray / Rayleigh-with-skull-phase-screen model (N1).

Each element is a flat 10 mm disc (far-field disc directivity, 1/r spreading). Along the straight
element->target ray we read ernie's labels and compute:
  * excess travel time vs water   tau_e = sum_l L_l (1/c_l - 1/c_w)
  * attenuation                   exp(-sum_l alpha_l L_l)
  * interface transmission        prod sqrt(T_I) with oblique fluid-fluid T_I at bone interfaces
                                  (incidence angle from the smoothed bone-surface normal; beyond the
                                  longitudinal critical angle T=0, i.e. shear conversion ignored)
  * rays through air (sinus/airway label 11) are blocked.
The skull is then a per-element "phase screen" (complex weight) applied to a Rayleigh sum.
Naive aiming: drive phases from water geometry. Corrected aiming: drive phases also cancel tau_e
(what a CT- or echo-derived skull map gives you, = ray-based time reversal).
"""
import numpy as np
from scipy import ndimage
from scipy.special import j1
from n1_common import PROPS, BONE, C_W, F0, alpha_np_per_m

OMEGA = 2 * np.pi * F0
K_W = OMEGA / C_W


class Volume:
    """Label volume with voxel size vs (mm) and origin (mm of voxel 0) in an axis-aligned frame."""

    def __init__(self, lab, vs=1.0, origin=(0, 0, 0)):
        self.lab = lab
        self.vs = float(vs)
        self.origin = np.asarray(origin, float)
        bone = np.isin(lab, BONE).astype(np.float32)
        sm = ndimage.gaussian_filter(bone, 1.5 / self.vs)
        self.grad = np.stack(np.gradient(sm), 0)  # points into bone

    def idx(self, pts_mm):
        return (np.asarray(pts_mm) - self.origin) / self.vs


def props_arrays(props=None, overrides=None):
    p = dict(PROPS if props is None else props)
    if overrides:
        p.update(overrides)
    n = 12
    c = np.ones(n) * C_W; rho = np.ones(n) * 1000; a = np.zeros(n)
    for k, (ck, rk, ak) in p.items():
        c[k], rho[k], a[k] = ck, rk, alpha_np_per_m(ak)
    return c, rho, a


def trace(vol, el_pos, target, step=0.5):
    """Trace straight rays element->target. Returns a dict of per-ray quantities (for MC reuse)."""
    el_pos = np.atleast_2d(el_pos); target = np.asarray(target, float)
    d = target - el_pos
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    ns = int(np.ceil(L.max() / step)) + 1
    s = np.arange(ns) * step
    valid = s[None, :] <= L[:, None]
    pts = el_pos[:, None, :] + u[:, None, :] * np.minimum(s[None, :], L[:, None])[..., None]
    ii = vol.idx(pts.reshape(-1, 3)).T
    lab = ndimage.map_coordinates(vol.lab, ii, order=0, mode="constant", cval=0).reshape(pts.shape[:2])
    lab = np.where(valid, lab, -1)
    nr = len(el_pos)
    Ll = np.zeros((nr, 12))
    for k in range(12):
        Ll[:, k] = ((lab == k).sum(1)) * step
    # transitions
    a_, b_ = lab[:, :-1], lab[:, 1:]
    tr = (a_ != b_) & (a_ >= 0) & (b_ >= 0)
    ri, si = np.nonzero(tr)
    l1, l2 = a_[ri, si], b_[ri, si]
    isb = np.isin(l1, BONE) ^ np.isin(l2, BONE)
    cosi = np.ones(len(ri))
    if isb.any():
        p = pts[ri[isb], si[isb]] + 0.5 * step * u[ri[isb]]
        gi = vol.idx(p).T
        g = np.stack([ndimage.map_coordinates(vol.grad[j], gi, order=1) for j in range(3)], 1)
        gn = np.linalg.norm(g, axis=1)
        cc = np.abs((g * u[ri[isb]]).sum(1)) / np.maximum(gn, 1e-9)
        cc[gn < 1e-4] = 1.0
        cosi[isb] = cc
    blocked = (lab == 11).any(1)
    # first scalp/bone entry distance (for heating/clearance stats)
    bone_any = np.isin(lab, BONE)
    first_bone = np.where(bone_any.any(1), np.argmax(bone_any, 1) * step, np.nan)
    return dict(L=L, u=u, Ll=Ll, ri=ri, l1=l1, l2=l2, cosi=cosi, blocked=blocked, nr=nr,
                first_bone=first_bone, bone_len=Ll[:, list(BONE)].sum(1))


def ray_weights(tr, c=None, rho=None, alpha=None, shear_floor=0.0):
    """Excess delay tau (s) and amplitude transmission A for each ray, for given label properties."""
    if c is None:
        c, rho, alpha = props_arrays()
    tau = (tr["Ll"] * 1e-3 * (1 / c[None, :] - 1 / C_W)).sum(1)
    att = np.exp(-(tr["Ll"] * 1e-3 * alpha[None, :]).sum(1))
    l1, l2, cosi = tr["l1"], tr["l2"], tr["cosi"]
    c1, c2, z1, z2 = c[l1], c[l2], rho[l1] * c[l1], rho[l2] * c[l2]
    sint = np.sqrt(np.clip(1 - cosi ** 2, 0, 1)) * c2 / c1
    ok = sint < 1
    cost = np.sqrt(np.clip(1 - sint ** 2, 0, 1))
    TI = np.where(ok, 4 * z1 * z2 * cosi * cost / np.maximum((z2 * cosi + z1 * cost) ** 2, 1e-30), shear_floor)
    logT = np.zeros(tr["nr"])
    np.add.at(logT, tr["ri"], 0.5 * np.log(np.maximum(TI, 1e-12)))
    A = att * np.exp(logT)
    A[tr["blocked"]] = 0.0
    return tau, A


def directivity(el_pos, el_nrm, pts, d_mm=10.0):
    """Far-field piston directivity 2 J1(ka sin th)/(ka sin th) for each element/point."""
    v = pts[None, :, :] - el_pos[:, None, :]
    r = np.linalg.norm(v, axis=2)
    cth = (v * el_nrm[:, None, :]).sum(2) / r
    sth = np.sqrt(np.clip(1 - cth ** 2, 0, 1))
    x = K_W * d_mm / 2 * 1e-3 * sth
    D = np.where(x < 1e-6, 1.0, 2 * j1(x) / np.maximum(x, 1e-9))
    D = np.where(cth > 0, D, 0.0)
    return D, r


def field(el_pos, el_nrm, drive_phase, A, tau, target, obs, d_mm=10.0, c_brain=1546.0, chunk=4000):
    """Complex pressure at obs points (per unit element surface pressure p0).
    Phase screen per element: exp(-i(k_w r + omega tau_e)); near the target the extra path is
    in brain (c_brain). Far-field disc: p = p0 (k a^2 / 2r) D(theta)."""
    a = d_mm / 2 * 1e-3
    k_b = OMEGA / c_brain
    rT = np.linalg.norm(el_pos - target, axis=1)
    w = A * np.exp(1j * (drive_phase - OMEGA * tau))
    out = np.empty(len(obs), complex)
    for i in range(0, len(obs), chunk):
        o = obs[i:i + chunk]
        D, r = directivity(el_pos, el_nrm, o, d_mm)
        rm = r * 1e-3
        ph = K_W * rT[:, None] * 1e-3 + k_b * (rm - rT[:, None] * 1e-3)
        out[i:i + chunk] = ((K_W * a ** 2 / 2) / rm * D * np.exp(-1j * ph) * w[:, None]).sum(0)
    return out


def drive_phases(el_pos, target, tau=None):
    rT = np.linalg.norm(el_pos - target, axis=1) * 1e-3
    ph = K_W * rT
    if tau is not None:
        ph = ph + OMEGA * tau
    return ph


def fwhm_1d(prof, x):
    m = prof.argmax(); h = prof[m] / 2
    i = m
    while i > 0 and prof[i] >= h:
        i -= 1
    j = m
    while j < len(prof) - 1 and prof[j] >= h:
        j += 1
    # linear interp
    def interp(i0, i1):
        p0, p1 = prof[i0], prof[i1]
        return x[i0] + (h - p0) / (p1 - p0 + 1e-30) * (x[i1] - x[i0])
    left = interp(i, i + 1) if prof[i] < h else x[0]
    right = interp(j - 1, j) if prof[j] < h else x[-1]
    return abs(right - left)
