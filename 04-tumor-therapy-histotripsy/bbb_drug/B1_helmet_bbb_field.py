"""
B1 (bbb_drug): BBB-opening pressure field of the FULL v3.1 helmet (594 elements) on ernie.

Extends Day 15 (15_bbb_opening_window.py), which used the 48 mm patch k-Wave field.
Model (fast, semi-analytic; NOT a full-wave skull simulation):
  * Elements: the CAD layout (ablate/cad_element_layout.csv), 10 mm discs, 500 kHz, rotated so the
    helmet axis points from ernie's head centre through the tumour and the shell centre sits on the
    tumour (the XYZ positioner does this). Water gap is >= 34 mm, so every scalp/brain point is in the
    far field of each element (Fraunhofer distance ~8 mm) -> each element = point source x piston
    directivity 2 J1(ka sin t)/(ka sin t). Checked against the full Rayleigh integral (ablate_common).
  * Skull: straight-ray phase screen through ernie's labels: psi_e = k0 * integral (1 - c_w/c) ds
    (Day 6 tissue speeds), amplitude a_e = T_int(theta) * exp(-alpha_bone L_bone) * exp(-alpha_brain L_brain).
    T_int = 0.70 at normal incidence (water/bone/water, Z 1.5 / 5.18 MRayl), falling to 0.15 at the
    32 deg longitudinal critical angle (assumption: shear mode-conversion floor).
    The phase/amplitude of each element is computed for the ray to the TARGET and applied to every
    brain point (isoplanatic assumption; good within ~1-2 cm of the focus, rough far away).
  * The result is normalised so the time-reversal (skull-corrected) focus = T x water focus.
    T (focal pressure transmission) is swept 0.20-0.60; baseline 0.40 (the value A08 used; Day 13c
    CT-based time reversal gave 0.39-0.43 for the patch). If ablate/results/A02_full_helmet_3d.csv
    exists, its T is used as the baseline instead.
  * Scalp and skull see the water field (no skull in the path). Worst case for scalp also multiplies
    by (1 + R) = 1.55, the standing wave from the skull reflection (R = 0.55, water/bone).
Saves results/B1_fields.npz (fields for TR and naive aiming, relative to element surface pressure 1 MPa).
"""
import sys, time, csv
from pathlib import Path
import numpy as np
from scipy import ndimage, special

CODE = Path("/home/user/work/sonic-eeg-code")
sys.path.insert(0, str(CODE / "ablate"))
import ablate_common as A

OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)
F0, CW = A.F0, 1500.0
K = 2 * np.pi * F0 / CW / 1e3            # rad/mm
A_EL = A.EL_D_MM / 2
SPEED = {k: v[0] for k, v in A.day6().PROPS.items()}
ALPHA_BONE = 8.0 * 0.5 ** 1.5 / 8.686 / 10     # Np/mm (8 dB/cm/MHz^1.5)
ALPHA_BRAIN = 0.6 * 0.5 ** 1.5 / 8.686 / 10
BONE = [4, 7, 8]

t0 = time.time()
lab, aff = A.load_ernie(str(CODE / "m2m_ernie"))
tc = A.tumor_center(lab)
bc, hc = A.head_geometry(lab)
axis = A.nrm(tc - hc)
pos_rel, nrm_el = A.helmet_layout(axis)
el = tc + pos_rel                                  # element centres, voxel mm
nE = len(el)
print(f"tumour {tc.round(1)}  axis {axis.round(3)}  {nE} elements")

# ---------------- straight-ray skull screen ----------------
cmap = np.full(32, CW); [cmap.__setitem__(k, v) for k, v in SPEED.items()]
bone = np.isin(lab, BONE).astype(np.float32)
gb = [ndimage.gaussian_filter(bone, 1.5, order=o) for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]


def ray_screen(src, dst, ds=0.25):
    """psi (rad), bone length, brain length, incidence angle at first bone entry (deg)."""
    L = np.linalg.norm(dst - src); n = int(L / ds)
    s = np.linspace(0, 1, n)[:, None]
    P = src[None] + s * (dst - src)[None]
    lb = ndimage.map_coordinates(lab, P.T, order=0, mode="constant", cval=0)
    c = cmap[lb]
    psi = K * np.sum(1 - CW / c) * (L / n)
    isb = np.isin(lb, BONE)
    Lb = isb.sum() * L / n
    Lbr = np.isin(lb, [1, 2, 3]).sum() * L / n
    th = 0.0
    if isb.any():
        i = np.argmax(isb); p = P[i]
        g = np.array([ndimage.map_coordinates(x, p[:, None], order=1)[0] for x in gb])
        if np.linalg.norm(g) > 1e-6:
            d = A.nrm(dst - src); th = np.degrees(np.arccos(min(1, abs(d @ A.nrm(g)))))
    return psi, Lb, Lbr, th


def screen_for(target, shift=np.zeros(3)):
    """Skull screen for all elements aimed at `target`, with the head shifted by `shift` mm
    (used later for registration error)."""
    out = np.array([ray_screen(e - shift, target - shift) for e in el])
    return out


def t_int(theta):
    th = np.asarray(theta)
    return np.where(th < 32, 0.70 * np.maximum(0.15 / 0.70, 1 - (th / 32) ** 4), 0.15)


scr = screen_for(tc)
psi, Lb, Lbr, th = scr.T
amp = t_int(th) * np.exp(-ALPHA_BONE * Lb) * np.exp(-ALPHA_BRAIN * Lbr)
print(f"ray screen: bone path {Lb.mean():.1f} +- {Lb.std():.1f} mm, incidence {np.median(th):.0f} deg median "
      f"({(th > 32).mean()*100:.0f}% beyond critical), phase sd {np.degrees(np.std(np.angle(np.exp(1j*psi)))):.0f} deg")


# ---------------- far-field element model ----------------
def field(obs, target, w_el, chunk=4096):
    """Complex pressure at obs (N x 3 mm) for element weights w_el (complex, per element), unit
    element surface pressure, elements phased geometrically to `target`. Point source x piston
    directivity; Rayleigh prefactor i k A / (2 pi r)."""
    area = np.pi * A_EL ** 2
    geo = np.exp(1j * K * np.linalg.norm(el - target, axis=1))      # geometric focusing phase
    W = (w_el * geo)[None]
    out = np.empty(len(obs), complex)
    for i in range(0, len(obs), chunk):
        d = obs[i:i + chunk, None, :] - el[None]                    # n x E x 3
        r = np.linalg.norm(d, axis=2)
        ct = np.clip(np.einsum("nej,ej->ne", d, nrm_el) / r, -1, 1)
        st = np.sqrt(1 - ct ** 2); x = K * A_EL * st
        D = np.where(x < 1e-6, 1.0, 2 * special.j1(x) / np.maximum(x, 1e-9)) * (ct > 0)
        out[i:i + chunk] = (1j * K * area / (2 * np.pi) * np.exp(-1j * K * r) / r * D * W).sum(1)
    return out


if __name__ == "__main__":
    # validation against the full Rayleigh integral (sub-patched discs, ablate_common)
    chk = np.array([tc, tc + 2 * axis, tc + 8 * A.nrm(np.cross(axis, [1, 0, 0]))])
    ff = np.abs(field(chk, tc, np.ones(nE)))
    ry = np.abs(A.rayleigh_field(pos_rel, A.EL_D_MM, np.zeros(3), chk - tc, sub=6))
    print("far-field vs Rayleigh (|p| per 1 MPa element):", ff.round(2), ry.round(2))
    G_water = ff[0]

    # skull-aware weights: time reversal = conj phase (perfect knowledge here), naive = none
    w_true = amp * np.exp(1j * psi)          # what the skull does to each element's wave
    T_model = abs(np.sum(w_true * np.exp(-1j * psi))) / nE
    T_naive_model = abs(np.sum(w_true)) / nE
    print(f"water gain G = {G_water:.1f}; model skull transmission TR {T_model:.3f}, naive {T_naive_model:.3f}")

    # observation sets
    brain = np.isin(lab, [1, 2])
    bi = np.array(np.nonzero(brain)).T.astype(float)
    # soft tissue outside the skull in the helmet's cone (scalp 5, muscle 10, eye 6)
    soft = np.isin(lab, [5, 10, 6])
    si = np.array(np.nonzero(soft)).T.astype(float)
    cone = (A.nrm(si - tc) @ axis) if False else ((si - tc) @ axis) / np.linalg.norm(si - tc, axis=1)
    si = si[cone > np.cos(np.deg2rad(95))]
    slab = lab[tuple(si.T.astype(int))]
    # outer skull table (bone voxel with a non-bone, non-brain neighbour on the outside)
    bm = np.isin(lab, BONE)
    outer = bm & ndimage.binary_dilation(np.isin(lab, [0, 5, 10, 6]), iterations=1)
    ki = np.array(np.nonzero(outer)).T.astype(float)
    kc = ((ki - tc) @ axis) / np.linalg.norm(ki - tc, axis=1)
    ki = ki[kc > np.cos(np.deg2rad(95))]
    # fine box around the tumour, 0.5 mm, 40 mm cube
    g = np.arange(-20, 20.01, 0.5)
    FX, FY, FZ = np.meshgrid(g, g, g, indexing="ij")
    fine = tc + np.c_[FX.ravel(), FY.ravel(), FZ.ravel()]
    print(f"points: brain {len(bi)}, soft {len(si)}, outer skull {len(ki)}, fine {len(fine)}")

    res = dict(tc=tc, axis=axis, el=el, psi=psi, amp=amp, Lb=Lb, theta=th, G_water=G_water,
               T_model=T_model, T_naive_model=T_naive_model, brain_idx=bi.astype(np.int16),
               soft_idx=si.astype(np.int16), soft_lab=slab, skull_idx=ki.astype(np.int16), fine_g=g)
    # brain/fine: skull screen applied, normalised by T_model so TR focus = T * water focus
    for name, w in (("tr", w_true * np.exp(-1j * psi) / T_model), ("naive", w_true / T_model)):
        res[f"brain_{name}"] = np.abs(field(bi, tc, w)).astype(np.float32) / G_water
        res[f"fine_{name}"] = np.abs(field(fine, tc, w)).astype(np.float32).reshape(FX.shape) / G_water
        print(f"  {name}: brain/fine done {time.time()-t0:.0f}s")
    # soft tissue + skull: water path, element phases as sent (TR sends conj(psi) phases)
    for name, w in (("tr", np.exp(-1j * psi)), ("naive", np.ones(nE))):
        res[f"soft_{name}"] = np.abs(field(si, tc, w)).astype(np.float32) / G_water
        res[f"skull_{name}"] = np.abs(field(ki, tc, w)).astype(np.float32) / G_water
        print(f"  {name}: soft/skull done {time.time()-t0:.0f}s")
    # All fields above are |p| / (G_water * p_el): i.e. in units of "water focal pressure".
    np.savez_compressed(OUT / "B1_fields.npz", **res)
    print(f"saved {OUT/'B1_fields.npz'} in {time.time()-t0:.0f}s")
