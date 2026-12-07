"""
SONIC-EEG Ablate: sonodynamic therapy (SDT) of a glioma with the v3.1 helmet.

5-ALA -> PpIX in tumour cells; low-intensity 500 kHz focused ultrasound activates PpIX -> ROS -> apoptosis.

Model (every number is either from a cited paper or labelled ASSUMPTION in the csv/notes):
  1. Dose metric: in-situ acoustic fluence  PHI = ISPTA x time  [J/cm^2]  (the dose used by the rat studies).
     ROS rate  ~  [PpIX]_rel x I_SPTA x h(MI),  h(MI) = 1/(1+(MI50/MI)^4) (ASSUMPTION: needs MI > ~0.2 to activate;
     all literature points sit at MI 0.4-0.6 where h~1).
  2. PpIX is used up (sono-bleaching) during a session: effective dose PHI_eff = PHI_b (1 - exp(-PHI/PHI_b))
     (ASSUMPTION, PHI_b = 6000 J/cm^2). Each new session re-doses 5-ALA.
  3. Cell survival  S = exp(-k x PpIX_rel x PHI_eff)   with k calibrated to Ohmura 2011 (rat C6, 1.04 MHz, 10 W/cm^2,
     5 min = 3000 J/cm^2 -> tumour area 61 % of sham -> volume ~48 % -> S ~ 0.48). Band: k x/÷ 2.
  4. PpIX selectivity tumour : normal brain = 20 (ASSUMPTION within the literature 10-50 range; sweep 5-50).
     PpIX_rel (tumour cells): core 1.0, enhancing margin 0.5, infiltrative rim 0.3 -> 0.1 (ASSUMPTION; 5-ALA crosses
     intact BBB poorly, rim is often non-fluorescent).
  5. Helmet field: Rayleigh integral from the CAD v3.1 element layout (594 elements, G=129), axisymmetric PSF,
     shift-invariant, steering gain loss compensated by drive. Skull pressure transmission T=0.40 (sweep 0.2-0.6).
  6. Plan: spot dwell times optimised (multiplicative/MLEM updates via FFT convolution) to give a uniform fluence in the
     planned volume (tumour 30 mm + 5 mm margin, optionally + infiltrative rim to 15 mm beyond the tumour edge).
  7. Limits: brain dT <= 2 C (steady Pennes bioheat, perfusion 0.0065 1/s, FFT Green's function),
     skull dT <= 2 C (same lumped skull model as A08: tau 90 s, bone 8 dB/(MHz^1.5 cm)), relaxed skull 6 C (A08),
     MI <= 0.6 in situ (Alpheus/Stummer level), max simultaneous foci 10 (ASSUMPTION).
  Treatment wall time t = max(t_brain, t_skull, t_MI).
"""
import os, sys, csv, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from pathlib import Path
from scipy import ndimage
sys.path.insert(0, "/home/user/work/sonic-eeg-code/ablate")
import ablate_common as A

OUT = Path(__file__).resolve().parent
FIGD = OUT / "figures"; FIGD.mkdir(exist_ok=True)

# ---------------- constants ----------------
F_MHZ = A.F0 / 1e6
Z_W = 1000 * 1500.0
Z_B = 1046 * 1546.0
ALPHA_BRAIN = 0.6 * F_MHZ ** 1.5 * 100 / 8.686           # Np/m (Day 6/17 table)
ALPHA_BONE = 8.0 * F_MHZ ** 1.5 * 100 / 8.686
K_BRAIN = 0.52; W_PERF = 0.0065; RHOC_BLOOD = 1050 * 3617.0  # 17_thermal_ablation.py (WM/GM average)
RHOC_BONE = 1850 * 1300.0; TAU_SKULL = 90.0; SKULL_DIST_MM = 40.0   # A08
DEPTH_BRAIN_MM = 30.0                                      # inner skull -> tumour centre (ASSUMPTION)
MI_SDT = 0.6
P_FOCUS = MI_SDT * np.sqrt(F_MHZ) * 1e6                    # Pa in situ
ISPPA = P_FOCUS ** 2 / (2 * Z_B) / 1e4                      # W/cm^2
MAX_FOCI = 10

# dose-response
PHI_OHM, S_OHM = 3000.0, 0.48
PHI_B = 6000.0
def phi_eff(phi): return PHI_B * (1 - np.exp(-np.asarray(phi, float) / PHI_B))
K0 = -np.log(S_OHM) / phi_eff(PHI_OHM)                     # per (J/cm^2) at PpIX_rel = 1
def h_mi(mi, mi50=0.2): return 1 / (1 + (mi50 / np.maximum(mi, 1e-6)) ** 4)
def survival(phi, ppix, k=K0): return np.exp(-k * ppix * phi_eff(phi))
SEL = 20.0

def ppix_tumour(r_mm, bbb=1.0):
    """PpIX_rel of tumour cells vs distance from tumour centre (mm)."""
    r = np.asarray(r_mm, float)
    out = np.where(r <= 15, 1.0, np.where(r <= 20, 0.5, 0.3 * np.exp(-(r - 20) / 9.1)))
    out = np.where(r > 20, np.minimum(out * bbb, 0.5), out)     # BBB opening helps only where BBB is intact
    return out

# ---------------- helmet PSF ----------------
def build_psf():
    f = OUT / "psf_rz.npz"
    pos, _ = A.helmet_layout(np.array([0, 0, 1.0]))
    if f.exists():
        d = np.load(f); return d["r"], d["z"], d["I"], float(d["G"]), d["gain_lat"], d["gain_ax"], len(pos)
    G = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)), sub=4)[0])
    r = np.arange(0, 66, 1.0); z = np.arange(-65, 66, 1.0)
    R, Z = np.meshgrid(r, z, indexing="ij")
    # average over two azimuths to symmetrise
    p = 0
    for ang in (0.0, np.pi / 2):
        obs = np.c_[R.ravel() * np.cos(ang), R.ravel() * np.sin(ang), Z.ravel()]
        p = p + np.abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), obs, sub=3)) ** 2 / 2
    I = (p / p.max()).reshape(R.shape)
    offs = np.array([0, 10, 20, 30.0])
    gl = [abs(A.rayleigh_field(pos, A.EL_D_MM, [o, 0, 0], np.array([[o, 0, 0]]), sub=3)[0]) for o in offs]
    ga = [abs(A.rayleigh_field(pos, A.EL_D_MM, [0, 0, -o], np.array([[0, 0, -o]]), sub=3)[0]) for o in offs]
    gl = np.array(gl) / gl[0]; ga = np.array(ga) / ga[0]
    np.savez(f, r=r, z=z, I=I, G=G, gain_lat=np.c_[offs, gl], gain_ax=np.c_[offs, ga])
    return r, z, I, G, np.c_[offs, gl], np.c_[offs, ga], len(pos)

r_psf, z_psf, I_rz, G, gain_lat, gain_ax, N_EL = build_psf()
A_EL = np.pi * (A.EL_D_MM / 2e3) ** 2

def psf3d(n):
    c = np.arange(n) - n // 2
    X, Y, Zz = np.meshgrid(c, c, c, indexing="ij")
    rr = np.hypot(X, Y)
    I3 = ndimage.map_coordinates(I_rz, [rr.ravel() / 1.0, (Zz.ravel() - z_psf[0]) / 1.0], order=1, mode="constant", cval=0).reshape(X.shape)
    I3[(rr > r_psf[-1]) | (np.abs(Zz) > z_psf[-1])] = 0
    return I3

def gain(dx, dy, dz):
    lat = np.hypot(dx, dy)
    return np.interp(lat, gain_lat[:, 0], gain_lat[:, 1]) * np.interp(np.abs(dz), gain_ax[:, 0], gain_ax[:, 1])

# ---------------- ernie crop ----------------
NG = 160          # 1 mm grid (wrap-safe for spots within +-30 and PSF within +-65)
lab_full, aff = A.load_ernie("/home/user/work/sonic-eeg-code/m2m_ernie")
tc = A.tumor_center(lab_full)
c0 = np.round(tc).astype(int)
lab = np.zeros((NG,) * 3, np.int16)
sl_src, sl_dst = [], []
for ax in range(3):
    a0 = c0[ax] - NG // 2; a1 = a0 + NG
    s0, s1 = max(a0, 0), min(a1, lab_full.shape[ax])
    sl_src.append(slice(s0, s1)); sl_dst.append(slice(s0 - a0, s1 - a0))
lab[tuple(sl_dst)] = lab_full[tuple(sl_src)]
cc = np.arange(NG) - NG // 2
X, Y, Zg = np.meshgrid(cc, cc, cc, indexing="ij")
RAD = np.sqrt(X ** 2 + Y ** 2 + Zg ** 2).astype(np.float32)
BRAIN = np.isin(lab, [1, 2, 3]) | (RAD <= 15)
print(f"tumour centre voxel {c0}, label {lab_full[tuple(c0)]}, G={G:.1f}, N_el={N_EL}, Isppa(MI {MI_SDT})={ISPPA:.2f} W/cm2")

PSF = psf3d(NG).astype(np.float32)
PSF_F = np.fft.rfftn(np.fft.ifftshift(PSF))
def conv(W): return np.fft.irfftn(np.fft.rfftn(W) * PSF_F, s=W.shape, axes=(0, 1, 2)).astype(np.float32)
def corr(W): return np.fft.irfftn(np.fft.rfftn(W) * np.conj(PSF_F), s=W.shape, axes=(0, 1, 2)).astype(np.float32)

# Pennes steady-state Green's function (FFT), q in W/m^3 -> dT in K, dx = 1 mm
kx = 2 * np.pi * np.fft.fftfreq(NG, d=1e-3); kz = 2 * np.pi * np.fft.rfftfreq(NG, d=1e-3)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
PEN = 1.0 / (K_BRAIN * (KX ** 2 + KY ** 2 + KZ ** 2) + W_PERF * RHOC_BLOOD)
del KX, KY, KZ
def pennes(q): return np.fft.irfftn(np.fft.rfftn(q) * PEN, s=q.shape, axes=(0, 1, 2))

# ---------------- planning ----------------
def plan(R_in, R_out, spacing=(2, 2, 3), iters=60):
    """Uniform unit fluence (peak-normalised dwell) over R_in < r <= R_out (brain only). Returns (W, Phi, mask)."""
    mask = (RAD > R_in) & (RAD <= R_out) & BRAIN
    spots = np.zeros_like(mask)
    sx, sy, sz = spacing
    sel = (X % sx == 0) & (Y % sy == 0) & (Zg % sz == 0) & (RAD <= R_out + 1) & (RAD > max(R_in - 1, 0))
    spots[sel] = True
    W = spots.astype(np.float32)
    W *= 1.0 / max(conv(W)[mask].mean(), 1e-9)
    norm = corr(mask.astype(np.float32)) + 1e-9
    for _ in range(iters):
        Phi = conv(W)
        ratio = np.where(mask, 1.0 / np.maximum(Phi, 1e-6), 0).astype(np.float32)
        W = W * np.maximum(corr(ratio) / norm, 0) ** 0.7
        W[~spots] = 0
    Phi = conv(W)
    s = np.percentile(Phi[mask], 5)                  # 95 % of the planned volume gets >= the prescribed fluence
    return W / s, Phi / s, mask

def evaluate(W, Phi, T=0.40, dT_brain=2.0, dT_skull=2.0, ppix_scale=1.0):
    """Per unit prescribed fluence (1 J/cm^2 at D95): focus on-time, element energy, heating constants.
    Returns times (s) per 1 J/cm^2 for each limit."""
    on_time = W.sum() / ISPPA                                     # s of single-focus emission per 1 J/cm^2
    idx = np.nonzero(W)
    g = gain(X[idx], Y[idx], Zg[idx])
    att = np.exp(-ALPHA_BRAIN * DEPTH_BRAIN_MM * 1e-3)
    p_el = P_FOCUS / (T * G * att * g)                             # Pa at the element faces
    I_el = p_el ** 2 / (2 * Z_W)                                   # W/m^2 during emission
    E_el_area = (W[idx] / ISPPA * I_el).sum()                      # J/m^2 at element faces per 1 J/cm^2
    rr = np.sqrt((W[idx] * (X[idx] ** 2 + Y[idx] ** 2)).sum() / W[idx].sum())
    conc = (A.SHELL_R_MM / SKULL_DIST_MM) ** 2 * (SKULL_DIST_MM / (SKULL_DIST_MM + rr)) ** 2
    c_skull = 2 * ALPHA_BONE * conc * TAU_SKULL / RHOC_BONE        # K per (W/m^2 time-averaged at element face)
    t_skull = c_skull * E_el_area / dT_skull                       # s per 1 J/cm^2
    q1 = 2 * ALPHA_BRAIN * Phi * 1e4                               # W/m^3 x s  (fluence J/m^2 -> energy density rate)
    dT1 = pennes(q1)                                               # K for a 1-s session delivering 1 J/cm^2
    t_brain = dT1.max() / dT_brain
    t_mi = on_time / MAX_FOCI
    p_el_max = p_el.max()
    return dict(on_time=on_time, t_skull=t_skull, t_brain=t_brain, t_mi=t_mi, E_el=E_el_area, c_skull=c_skull,
                p_el_kPa=p_el_max / 1e3, p_el_centre_kPa=P_FOCUS / (T * G * att) / 1e3, r_rms=rr, dT1=dT1)

def phi_in(minutes, ev, extra_skull_K=0.0, dT_skull=2.0):
    """Fluence (J/cm^2 at D95) deliverable in `minutes` given limits; extra_skull_K = steady skull rise already used."""
    t = minutes * 60
    lim = [t / ev["t_brain"], t / ev["t_mi"]]
    frac = max(dT_skull - extra_skull_K, 0) / dT_skull
    lim.append(t / ev["t_skull"] * frac)
    return min(lim), int(np.argmin(lim))

LIMNAMES = ["brain heating", "MI / focus time", "skull heating"]

if __name__ == "__main__":
    import pickle
    res = {}
    # plans: (a) tumour+margin r<=20, (b) +rim r<=30, (c) shell 15-30 (histotripsy core), radius sweep
    for name, rin, rout in [("R20", 0, 20), ("R30", 0, 30), ("shell15_30", 15, 30), ("R15", 0, 15), ("R25", 0, 25)]:
        W, Phi, mask = plan(rin, rout)
        ev = evaluate(W, Phi)
        print(name, {k: (round(v, 4) if isinstance(v, float) else None) for k, v in ev.items() if k != "dT1"})
        res[name] = (W, Phi, mask, ev)
    with open(OUT / "plans.pkl", "wb") as f:
        pickle.dump({k: (v[0].astype(np.float32), v[1].astype(np.float32), v[2], {kk: vv for kk, vv in v[3].items() if kk != "dT1"},
                         v[3]["dT1"].astype(np.float32)) for k, v in res.items()}, f)
    np.save(OUT / "lab_crop.npy", lab)
    json.dump(dict(G=G, N_EL=N_EL, ISPPA=ISPPA, P_FOCUS=P_FOCUS, K0=K0, tc=list(map(float, tc))), open(OUT / "consts.json", "w"))
