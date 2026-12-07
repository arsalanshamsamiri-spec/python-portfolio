"""Tolerance of a skull model to measurement errors, by straight-ray phase perturbation (no sims),
validated against a few real TR sims of noisy models (validate_noise.py).
For a column model the TR phase of element k is phi_k = omega * sum_i L_i / c_i along the element->target ray.
Changing a boundary depth by delta (mm) swaps delta/cos(theta_k) of one layer for the one below it."""
import sys; sys.path.insert(0, "skull_model")
from core import *

OMEGA = 2 * np.pi * m.F0
_th = np.arctan2(np.abs(m.Y_MM[m.ELEM_COLS] - m.Y_MM[m.TARGET[1]]), m.X_MM[m.TARGET[0]] - m.X_MM[AR])
COS = np.cos(_th)
CW, CS, CB, CBR, CD = A["water"][0], A["soft"][0], A["bone"][0], A["brain"][0], 2300.0


def dphase(dp):
    """phase change (rad, 64) for parameter errors dp (dict of 64-vectors in mm). Keys: d_water, d_soft, d_bone,
    d_outer, d_diploe (layer thicknesses; everything below shifts, brain fills the rest)."""
    z = np.zeros(64); g = lambda k: dp.get(k, z) * 1e-3
    s = g("d_water") * (1 / CW - 1 / CBR) + g("d_soft") * (1 / CS - 1 / CBR) + g("d_bone") * (1 / CB - 1 / CBR)
    s = s + g("d_diploe") * (1 / CD - 1 / CB)        # diploe replaces compact inside a fixed total bone
    return OMEGA * s / COS


def smooth_noise(rng, sigma_mm, corr_el, n=64):
    x = rng.standard_normal(n + 6 * corr_el)
    if corr_el > 0: x = ndimage.gaussian_filter1d(x, corr_el)
    x = x[3 * corr_el:3 * corr_el + n]
    return sigma_mm * x / x.std()
