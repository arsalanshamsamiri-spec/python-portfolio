"""
histo_kill: shared models for "does histotripsy destroy the whole tumour accurately in < 20 min?"

Pieces (every number has a source or is labelled ASSUMPTION):
  1. Cavitation probability per pulse  P(p-) = 0.5*[1 + erf((p- - p_t)/(sqrt(2)*sigma))]
       intrinsic : p_t = 26 MPa (project design value; Vlaisavljevich 2015 UMB 41:1651 Table 2 gives 25.0-26.1 MPa
                   at 500 kHz in soft tissue/agarose/water), sigma = 2.0 MPa (same table: 1.8-2.2 MPa at 500 kHz)
       nanodroplet: p_t = 10.8 MPa, sigma = 1.6 MPa (Vlaisavljevich 2013 Theranostics 3:851: 10.77 +- 0.32 MPa,
                   15-85 % transition width 3.17 MPa -> sigma = width/2; 2-cycle 500 kHz pulses, PFP droplets)
  2. Cell kill vs number of cavitation events at a voxel:  surviving fraction S = exp(-N_eff / n0)
       N_eff = sum over pulses of P_cav(p at that voxel) * e(dt)   (e = memory efficiency, below)
       intrinsic n0 = 30 (range 10-100), ASSUMPTION calibrated to: Wang 2012 UMB (RBC phantom, memory-free
         dt=200 ms: 25 % of focal area damaged after 17 pulses, whole zone exposed by 100 pulses),
         Haskell 2025 UMB 51:909 (ex vivo bovine brain, 700 kHz, 40 MPa, 0.5 mm HCP lattice with ~1.5 mm clouds:
         near-homogeneous lysis by 30 pulses/location), Duclos 2023 IJH (mouse brain tumour, 1 MHz:
         damage plateaus after 10-20 pulses at one point).
       nanodroplet n0 = 300 (range 100-500), ASSUMPTION calibrated to Vlaisavljevich 2013 Theranostics:
         RBC phantom with droplets, 10 Hz: >75 % of focal zone fractionated by 1000 pulses, >95 % by 1500.
         (droplet clouds are sparser than intrinsic clouds). PFH droplets needed: PFP droplets are used up in
         < 50 pulses, PFH survive > 1000 pulses (Vlaisavljevich et al. 2016 UMB, droplet composition).
  3. Bubble-cloud memory (Wang, Xu, Hall et al. 2012 UMB 38:753 "An efficient treatment strategy for
     histotripsy by removing cavitation memory"): residual nuclei make the next cloud repeat the same pattern,
     so pulses fired soon after each other at one spot waste dose. Pulses to damage 25 % of the zone:
     199 at dt = 2 ms vs 17 at dt = 200 ms (12x); full exposure needed 500 pulses at 50 ms vs 100 at 200 ms.
     Efficiency anchors used (log-linear in dt): e(2 ms)=0.085, e(50 ms)=0.20, e(>=200 ms)=1.0.
  4. Field: v3.1 CAD layout (594 elements, cad_element_layout.csv) and the project's Rayleigh model
     (one phase per element). Skull = transmission T x per-element phase error screen.
  5. Skull heating: the A08 lumped model unchanged (bone 8 dB/(MHz^1.5 cm), beam concentration
     (120/40)^2, tau = 90 s). Limit used: skull dT <= 4 C (ASSUMPTION; Michigan transcranial histotripsy
     reports < 4 C, Gerhardson et al.), which keeps CEM43 <= 1.25 min over 20 min.
"""
import sys, os
from pathlib import Path
import numpy as np
from scipy.special import erf

ABL = Path("/home/user/work/sonic-eeg-code/ablate")
sys.path.insert(0, str(ABL))
import ablate_common as A  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)

F0 = A.F0; C = A.C_WATER; K = 2 * np.pi * F0 / C * 1e-3   # rad / mm

MOD = {
    "intrinsic":   dict(p_t=26.0, sigma=2.0, n0=30.0, od_grid=(1.2, 1.4, 1.6, 1.8)),
    "nanodroplet": dict(p_t=10.8, sigma=1.6, n0=300.0, od_grid=(1.4, 1.8, 2.2, 2.6, 3.0)),
}
KILL_S = 0.01        # a voxel counts as destroyed when <= 1 % of cells survive (2-log kill)
HEALTHY_S = 0.10     # healthy voxel counted as destroyed when >= 90 % of cells are killed

# hardware / safety ASSUMPTIONS
P_EL_MAX = 1.0       # MPa at the element face, 500 kHz PZT, short pulses (ASSUMPTION; check a datasheet)
PRF_HW_MAX = 2000.0  # Hz total pulse rate the pulsers can sustain (ASSUMPTION; Haskell 2025 ran 500 Hz)
DT_LIMIT = 4.0       # C skull rise
TAU = 90.0; SKULL_DIST = 40.0
MOVE_S = 1.0         # s per positioner move between blocks (ASSUMPTION)


def p_cav(p, mod):
    m = MOD[mod]
    return 0.5 * (1 + erf((p - m["p_t"]) / (np.sqrt(2) * m["sigma"])))


_LOG_ANCH = np.log([2e-3, 50e-3, 200e-3]); _E_ANCH = np.array([0.085, 0.20, 1.0])
def mem_eff(dt_s):
    """Fraction of a pulse's cell-killing that is 'new' when the same spot was hit dt seconds ago."""
    x = np.log(np.clip(dt_s, 2e-3, 200e-3))
    return np.interp(x, _LOG_ANCH, _E_ANCH)


def survival(n_eff, mod, n0=None):
    return np.exp(-n_eff / (n0 or MOD[mod]["n0"]))


# ------------------------------------------------------------------ helmet field
_LAY = None
def layout():
    global _LAY
    if _LAY is None:
        _LAY = A.helmet_layout(np.array([0, 0, 1.0]))[0]
    return _LAY


def subpoints(sub=2):
    pos = layout() * 1e-3
    nrm_ = -pos / np.linalg.norm(pos, axis=1)[:, None]
    r_el = A.EL_D_MM / 2 * 1e-3
    g = (np.arange(sub) + 0.5) / sub * 2 - 1
    U, V = np.meshgrid(g, g); m = U ** 2 + V ** 2 <= 1
    U, V = U[m] * r_el, V[m] * r_el
    pts = []
    for p, n in zip(pos, nrm_):
        a = A.nrm(np.cross(n, [0.3, 0.5, 0.8])); b = np.cross(n, a)
        pts.append(p + U[:, None] * a + V[:, None] * b)
    return np.concatenate(pts), len(U), np.pi * r_el ** 2 / len(U)


def field_matrix(obs_mm, sub=2):
    """H[obs, element]: complex pressure at obs from each element driven with unit amplitude and
    its own centre phase for focusing at the origin (so field = H @ w, w = per-element complex weight)."""
    k = 2 * np.pi * F0 / C
    pts, ns, dA = subpoints(sub)
    pos = layout() * 1e-3
    ph = np.repeat(np.exp(1j * k * np.linalg.norm(pos, axis=1)), ns)
    obs = np.atleast_2d(obs_mm) * 1e-3
    ne = len(pos)
    H = np.empty((len(obs), ne), np.complex64)
    for i in range(0, len(obs), 64):
        r = np.linalg.norm(pts[None] - obs[i:i + 64, None], axis=2)
        v = (1j * k / (2 * np.pi)) * np.exp(-1j * k * r) / r * ph[None] * dA
        H[i:i + 64] = v.reshape(len(v), ne, ns).sum(2)
    return H


def phase_screen_chol(ell_mm=20.0):
    """Cholesky factor for a smooth Gaussian random phase field over the element positions
    (squared-exponential covariance, correlation length ell along the shell). ASSUMPTION: skull
    thickness/speed varies smoothly over ~1-3 cm, so neighbouring elements see similar errors."""
    p = layout(); d = np.linalg.norm(p[:, None] - p[None], axis=2)
    Cv = np.exp(-d ** 2 / (2 * ell_mm ** 2)) + 1e-6 * np.eye(len(p))
    return np.linalg.cholesky(Cv)


def heating_dT(p_el_MPa, prf_total, cycles=2):
    """A08 lumped skull model (unchanged constants). Returns steady skull rise in C."""
    rho_c = 1000 * 1500.0
    I_el = (p_el_MPa * 1e6) ** 2 / (2 * rho_c)
    conc = (A.SHELL_R_MM / SKULL_DIST) ** 2
    alpha = 8.0 * (F0 / 1e6) ** 1.5 * 100 / 8.686
    duty = cycles / F0 * prf_total
    q = 2 * alpha * I_el * conc * duty
    return q * TAU / (1850 * 1300.0)


def max_prf_heat(p_el_MPa, cycles=2, dT_limit=DT_LIMIT):
    per_hz = heating_dT(p_el_MPa, 1.0, cycles)
    return dT_limit / per_hz


def cem43_skull(dT, minutes):
    """CEM43 for a skull sitting at 37+dT for `minutes` (upper bound; ignores the warm-up)."""
    Tk = 37 + dT
    R = 0.5 if Tk >= 43 else 0.25
    return minutes * R ** (43 - Tk)
