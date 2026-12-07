"""F3 common: synthetic brain network in ernie space, 4-shell sphere EEG lead field,
Wilson-Cowan network simulator, fUSI (power Doppler) forward model.
SYNTHETIC-NETWORK DEMO. Region positions are MNI atlas-like coordinates mapped
into ernie with SimNIBS MNI2Conform_nonl, then snapped to the nearest grey matter.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import nibabel as nib
from scipy import ndimage

ERNIE = "/home/user/ernie/m2m_ernie"
WORK = "/home/user/work/F3"
CACHE = os.path.join(WORK, "cache")
os.makedirs(CACHE, exist_ok=True)

# ---------------------------------------------------------------- regions
# (name, MNI xyz mm, network, kind)  kind: 'cx' cortical (open field), 'deep' (weak EEG)
# DLPFC candidate sites follow Fox et al. 2012 (Biol Psychiatry 72:595) target list:
# 5-cm rule (-41,16,54), BA9 (-36,39,43), BA46 (-44,40,29), Fox optimum (-38,44,26);
# plus an anterior site and the Beam-F3 site (computed from ernie's F3 electrode).
REGIONS = [
    ("sgACC",      (4, 16, -10),   "limbic", "deep"),   # Fox 2012 sgACC seed (6,16,-10)
    ("LDLPFC_5cm", (-41, 16, 54),  "exec", "cx"),
    ("LDLPFC_F3",  None,           "exec", "cx"),        # Beam F3 projection (filled below)
    ("LDLPFC_BA9", (-36, 39, 43),  "exec", "cx"),
    ("LDLPFC_BA46", (-44, 40, 29), "exec", "cx"),
    ("LDLPFC_Fox", (-38, 44, 26),  "exec", "cx"),
    ("LDLPFC_ant", (-30, 54, 18),  "exec", "cx"),
    ("RDLPFC",     (40, 38, 30),   "exec", "cx"),
    ("dACC",       (0, 24, 32),    "salience", "cx"),
    ("L_insula",   (-36, 12, 0),   "salience", "cx"),
    ("R_insula",   (36, 12, 0),    "salience", "cx"),
    ("mPFC",       (0, 54, -4),    "dmn", "cx"),
    ("PCC",        (0, -52, 28),   "dmn", "cx"),
    ("L_angular",  (-46, -66, 32), "dmn", "cx"),
    ("R_angular",  (46, -66, 32),  "dmn", "cx"),
    ("L_hippo",    (-26, -22, -14), "limbic", "deep"),
    ("R_hippo",    (26, -22, -14), "limbic", "deep"),
    ("L_amyg",     (-22, -4, -18), "limbic", "deep"),
    ("R_amyg",     (22, -4, -18),  "limbic", "deep"),
    ("L_NAcc",     (-10, 12, -8),  "limbic", "deep"),
    ("R_NAcc",     (10, 12, -8),   "limbic", "deep"),
    ("L_thal",     (-10, -18, 8),  "subcx", "deep"),
    ("R_thal",     (10, -18, 8),   "subcx", "deep"),
    ("L_caud",     (-12, 12, 10),  "subcx", "deep"),
    ("R_caud",     (12, 12, 10),   "subcx", "deep"),
    ("L_M1",       (-38, -22, 58), "smn", "cx"),
    ("R_M1",       (38, -22, 58),  "smn", "cx"),
    ("L_S1",       (-44, -30, 50), "smn", "cx"),
    ("R_S1",       (44, -30, 50),  "smn", "cx"),
    ("L_A1",       (-50, -22, 8),  "aud", "cx"),
    ("R_A1",       (50, -22, 8),   "aud", "cx"),
    ("L_V1",       (-8, -94, 2),   "vis", "cx"),
    ("R_V1",       (8, -94, 2),    "vis", "cx"),
]
NAMES = [r[0] for r in REGIONS]
N = len(REGIONS)
DLPFC_IDX = [i for i, n in enumerate(NAMES) if n.startswith("LDLPFC")]
SGACC = NAMES.index("sgACC")
F3IDX = NAMES.index("LDLPFC_F3")

EEG_DROP = {"F9", "F10", "FT9", "FT10", "T9", "T10", "TP9", "TP10", "P10", "PO9", "PO10"}


def load_labels():
    img = nib.load(os.path.join(ERNIE, "final_tissues.nii.gz"))
    lab = np.asarray(img.dataobj).squeeze().astype(np.int16)
    return lab, img.affine


def load_eeg():
    names, pos = [], []
    for line in open(os.path.join(ERNIE, "eeg_positions/EEG10-10_UI_Jurak_2007.csv")):
        p = line.strip().split(",")
        if p[0] != "Electrode" or p[4] in EEG_DROP:
            continue
        names.append(p[4]); pos.append([float(v) for v in p[1:4]])
    return names, np.array(pos)


def mni_to_ernie(mni):
    d = nib.load(os.path.join(ERNIE, "toMNI/MNI2Conform_nonl.nii.gz"))
    field = np.asarray(d.dataobj)
    ijk = np.linalg.solve(d.affine, np.r_[mni, 1.0])[:3]
    out = [ndimage.map_coordinates(field[..., k], ijk[:, None], order=1)[0] for k in range(3)]
    return np.array(out)


def world_to_vox(aff, xyz):
    xyz = np.atleast_2d(xyz)
    return (np.linalg.inv(aff) @ np.c_[xyz, np.ones(len(xyz))].T)[:3].T


def vox_to_world(aff, ijk):
    ijk = np.atleast_2d(ijk)
    return (aff @ np.c_[ijk, np.ones(len(ijk))].T)[:3].T


def build_regions():
    """Return dict with ernie-space positions, depth from scalp, brain grid, electrodes."""
    f = os.path.join(CACHE, "regions.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    lab, aff = load_labels()
    gm = lab == 2
    brain = (lab == 1) | (lab == 2)
    head = lab > 0
    # fill sinuses/airways slice by slice so 'depth' means distance to the OUTER scalp
    for k in range(head.shape[2]):
        head[:, :, k] = ndimage.binary_fill_holes(head[:, :, k])
    surf = head & ~ndimage.binary_erosion(head)
    sp = vox_to_world(aff, np.array(np.nonzero(surf)).T)
    # nearest-GM lookup
    _, gm_idx = ndimage.distance_transform_edt(~gm, return_indices=True)
    enames, epos = load_eeg()
    # Beam-F3 cortical target: ray from F3 toward head centre, first GM voxel
    f3 = epos[enames.index("F3")]
    centre = vox_to_world(aff, np.array(np.nonzero(brain)).mean(1))[0]
    u = (centre - f3) / np.linalg.norm(centre - f3)
    f3t = None
    for s in np.arange(0, 60, 0.5):
        ijk = np.round(world_to_vox(aff, f3 + s * u)[0]).astype(int)
        if gm[tuple(ijk)]:
            f3t = f3 + s * u; break
    pos, mni_mapped = [], []
    for name, mni, net, kind in REGIONS:
        if mni is None:
            p = f3t
        else:
            p = mni_to_ernie(np.array(mni, float))
        mni_mapped.append(p.copy())
        ijk = np.clip(np.round(world_to_vox(aff, p)[0]).astype(int), 0, np.array(lab.shape) - 1)
        snap = np.array([gm_idx[k][tuple(ijk)] for k in range(3)])
        pos.append(vox_to_world(aff, snap)[0])
    pos = np.array(pos)
    # helmet-accessible scalp: above the ear line (fiducial LPA/RPA z ~ -24 mm in ernie)
    from scipy.spatial import cKDTree
    tree = cKDTree(sp[sp[:, 2] > -20])
    dep = tree.query(pos)[0]
    # source grid: brain voxels on 4 mm lattice
    sub = np.zeros_like(brain); sub[::4, ::4, ::4] = True
    grid = vox_to_world(aff, np.array(np.nonzero(brain & sub)).T)
    out = dict(pos=pos, depth=dep, grid=grid, enames=np.array(enames), epos=epos,
               f3_scalp=f3, f3_target=f3t, centre=centre, mni_mapped=np.array(mni_mapped))
    np.savez(f, **out)
    return out


# ---------------------------------------------------------------- 4-shell sphere EEG
# Conductivities S/m: brain 0.33, CSF 1.79 (Baumann 1997), skull 0.0105 (brain:skull ~1:30,
# Dannhauer 2011; Oostendorp 2000 ~1:15), scalp 0.43. Radii fractions after Stok 1987 style.
TRUE_SHELL = dict(rf=(0.85, 0.88, 0.94, 1.0), sig=(0.33, 1.79, 0.0105, 0.43))


def fit_sphere(pts):
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    o = c[:3]; R = np.sqrt(c[3] + o @ o)
    return o, R


def shell_coeffs(radii, sig, nmax=200):
    """Surface coefficient s_n for a unit monopole at radius b in layer 1, factor b^n removed:
    phi(R) = 1/(4 pi sig1) * sum_n b^n s_n P_n(cos g)."""
    K = len(radii)
    s = np.zeros(nmax + 1)
    if K == 1:
        n = np.arange(1, nmax + 1)
        s[1:] = (2 * n + 1) / n * radii[0] ** -(n + 1.0)
        return s
    for n in range(1, nmax + 1):
        m = 2 * K - 1
        M = np.zeros((m, m)); rhs = np.zeros(m)
        # unknowns: a (layer1, scaled by 1/(4pi sig1)), then A_k,B_k for k=2..K (same scaling)
        def col(k):  # index of A_k
            return 1 + 2 * (k - 2)
        eq = 0
        for k in range(1, K):  # boundary between layer k and k+1 at radii[k-1]
            r = radii[k - 1]
            # potential continuity
            if k == 1:
                M[eq, 0] = r ** n; rhs[eq] = -(r ** -(n + 1))
                dl_a = n * r ** (n - 1); dl_src = -(n + 1) * r ** -(n + 2)
            else:
                M[eq, col(k)] = r ** n; M[eq, col(k) + 1] = r ** -(n + 1)
            M[eq, col(k + 1)] -= r ** n; M[eq, col(k + 1) + 1] -= r ** -(n + 1)
            eq += 1
            # current continuity
            sk, sk1 = sig[k - 1], sig[k]
            if k == 1:
                M[eq, 0] = sk * dl_a; rhs[eq] = -sk * dl_src
            else:
                M[eq, col(k)] = sk * n * r ** (n - 1); M[eq, col(k) + 1] = -sk * (n + 1) * r ** -(n + 2)
            M[eq, col(k + 1)] -= sk1 * n * r ** (n - 1); M[eq, col(k + 1) + 1] -= sk1 * (-(n + 1)) * r ** -(n + 2)
            eq += 1
        R = radii[-1]
        M[eq, col(K)] = n * R ** (n - 1); M[eq, col(K) + 1] = -(n + 1) * R ** -(n + 2)
        x = np.linalg.solve(M, rhs)
        s[n] = x[col(K)] * R ** n + x[col(K) + 1] * R ** -(n + 1)
    return s


def leadfield(src, elec, o, R, rf, sig, nmax=200, avgref=True):
    """Dipole lead field (n_elec, n_src, 3), volts per A*m, average reference.
    Sources clipped radially to 0.97 * brain radius (sphere-model limitation)."""
    radii = np.array(rf, float)  # normalised units (outer radius 1)
    s = shell_coeffs(radii, sig, nmax)
    r0 = (src - o) / R
    b = np.linalg.norm(r0, axis=1)
    bmax = 0.97 * radii[0]
    scale = np.minimum(1.0, bmax / b)
    r0 = r0 * scale[:, None]; b = b * scale
    r0h = r0 / b[:, None]
    re = elec - o
    reh = re / np.linalg.norm(re, axis=1)[:, None]
    L = np.zeros((len(elec), len(src), 3))
    for j0 in range(0, len(src), 2000):
        sl = slice(j0, j0 + 2000)
        x = reh @ r0h[sl].T  # (E,S) cos gamma
        bb = b[sl][None, :]
        P_prev, P = np.ones_like(x), x.copy()
        dP_prev, dP = np.zeros_like(x), np.ones_like(x)
        rad = np.zeros_like(x); tan = np.zeros_like(x)
        for n in range(1, nmax + 1):
            bn1 = bb ** (n - 1) * s[n]
            rad += n * bn1 * P
            tan += bn1 * dP
            # recursion to n+1
            P_next = ((2 * n + 1) * x * P - n * P_prev) / (n + 1)
            dP_next = dP_prev + (2 * n + 1) * P
            P_prev, P = P, P_next
            dP_prev, dP = dP, dP_next
        # grad = rad * r0h + tan * (reh - x r0h)
        g = rad[..., None] * r0h[sl][None] + tan[..., None] * (reh[:, None, :] - x[..., None] * r0h[sl][None])
        L[:, sl, :] = g / (4 * np.pi * sig[0])
    L /= (R * 1e-3) ** 2  # normalised -> physical (R in mm -> m): V per A*m
    if avgref:
        L -= L.mean(0, keepdims=True)
    return L


# ---------------------------------------------------------------- connectivity
def base_connectivity(rng, within=0.30, bg=0.04, homol=0.40, sg=1.5):
    """Symmetric effective coupling (dimensionless), with sign. Within-network +,
    weak distance-decaying background, DMN/exec mild negative, sgACC-DLPFC subject-specific
    negative couplings (one 'hot spot'), modelled after Fox 2012 / Fox 2005 anticorrelation."""
    nets = [r[2] for r in REGIONS]
    C = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            w = bg
            if nets[i] == nets[j]:
                w = within
            if {nets[i], nets[j]} == {"dmn", "exec"}:
                w = -0.06
            if {nets[i], nets[j]} == {"limbic", "dmn"}:
                w = 0.15
            if {nets[i], nets[j]} == {"salience", "exec"}:
                w = 0.15
            # homologous L/R pairs
            if NAMES[i][2:] == NAMES[j][2:] and NAMES[i][:2] in ("L_", "R_") and NAMES[j][:2] in ("L_", "R_"):
                w = homol
            w *= np.exp(rng.normal(0, 0.25))
            C[i, j] = C[j, i] = w
    # DLPFC candidates: correlated among themselves (strongly, neighbouring cortex)
    for a in DLPFC_IDX:
        for b in DLPFC_IDX:
            if a < b:
                C[a, b] = C[b, a] = 0.8 * within * np.exp(rng.normal(0, 0.2))
    # subject-specific sgACC <-> DLPFC anticorrelation pattern
    w = -rng.uniform(0.02, 0.22, len(DLPFC_IDX))
    hot = rng.integers(len(DLPFC_IDX))
    w[hot] = -rng.uniform(0.25, 0.40)
    for k, a in enumerate(DLPFC_IDX):
        C[SGACC, a] = C[a, SGACC] = sg * w[k]
    return C


# ---------------------------------------------------------------- Jansen-Rit network
# Jansen & Rit 1995 (Biol Cybern 73:357) standard parameters; network coupling as in
# David & Friston 2003 / Sotero 2007 style (extrinsic input to pyramidal-cell excitatory PSP).
JR = dict(A=3.25, Bm=22.0, a=100.0, b=50.0, C=135.0, e0=2.5, v0=6.0, r=0.56,
          p0=220.0, sig_fast=60.0, sig_slow=25.0, tau_slow=5.0, K=5.0, fr0=3.27)


def Sjr(v, p=JR):
    return 2 * p["e0"] / (1 + np.exp(p["r"] * (p["v0"] - v)))


def slow_gain(C, rho=0.8):
    """Global coupling so the slow linear network is stable: G * lambda_max(C) = rho."""
    lam = np.linalg.eigvalsh(C).max(-1)
    return np.where(lam > 1e-9, rho / np.maximum(lam, 1e-9), 0.0)


def ou_step_params(dt, p=JR):
    a = np.exp(-dt / p["tau_slow"])
    return a, p["sig_slow"] * np.sqrt(1 - a ** 2)


NETS = sorted(set(r[2] for r in REGIONS))
NET_ID = np.array([NETS.index(r[2]) for r in REGIONS])


def simulate_slow(C, T, dt=0.1, rng=None, p=JR, rho=0.8, burn=60.0, shared=0.0):
    """Infraslow network state u (input rate, 1/s): multivariate OU
    tau du/dt = -u + G C u + noise (linear stochastic FC model, cf. Honey 2009, Messe 2014).
    Returns (n,B,N) float32."""
    rng = rng or np.random.default_rng()
    B = C.shape[0]
    G = slow_gain(C, rho)[:, None, None]
    M = G * C
    a, s = ou_step_params(dt, p)
    nb = int(burn / dt); n = int(round(T / dt))
    u = np.zeros((B, N)); out = np.zeros((n, B, N), np.float32)
    for t in range(nb + n):
        z = rng.standard_normal((B, N))
        if shared > 0:   # part of the slow drive is common to a network (shared afferent input; assumption)
            z = np.sqrt(1 - shared) * z + np.sqrt(shared) * rng.standard_normal((B, len(NETS)))[:, NET_ID]
        u = a * u + (1 - a) * np.matmul(M, u[..., None])[..., 0] + s * z
        if t >= nb:
            out[t - nb] = u
    return out


def simulate_jr(C, T, dt=0.001, rng=None, stim=None, record_every=1, p=JR, x0=None, rho=0.8, u_in=None):
    """Two-timescale model: Jansen-Rit local masses (fast, alpha-band EEG) driven by
    infraslow network fluctuations u (coupled through C, see simulate_slow) plus weak fast
    coupling K on firing deviations. stim(t_index)->(B,N) extra input (1/s).
    Returns rec (n_rec,B,N,2): [...,0] = y1-y2 (mV, EEG proxy), [...,1] = afferent synaptic input rate (1/s), haemodynamic drive."""
    rng = rng or np.random.default_rng()
    B = C.shape[0]
    nst = int(round(T / dt))
    A, Bm, a, b, Cc = p["A"], p["Bm"], p["a"], p["b"], p["C"]
    C1, C2, C3, C4 = Cc, 0.8 * Cc, 0.25 * Cc, 0.25 * Cc
    if x0 is None:
        y = np.zeros((6, B, N)); y[0] = 0.1; y[1] = 20.0; y[2] = 15.0; u = np.zeros((B, N))
    else:
        y, u = x0[0].copy(), x0[1].copy()
    out = np.zeros((nst // record_every, B, N, 2), np.float32)
    CT = np.transpose(C, (0, 2, 1)).copy()
    M = slow_gain(C, rho)[:, None, None] * C
    aS, sS = ou_step_params(dt, p)
    fr0 = p["fr0"]
    for t in range(nst):
        v = y[1] - y[2]
        fr = Sjr(v, p)
        net = np.matmul((fr - fr0)[:, None, :], CT)[:, 0, :]
        inp_det = p["p0"] + u + p["K"] * net
        if stim is not None:
            inp_det = inp_det + stim(t)
        inp = inp_det + p["sig_fast"] * rng.standard_normal((B, N))
        dy3 = A * a * fr - 2 * a * y[3] - a * a * y[0]
        dy4 = A * a * (inp + C2 * Sjr(C1 * y[0], p)) - 2 * a * y[4] - a * a * y[1]
        dy5 = Bm * b * C4 * Sjr(C3 * y[0], p) - 2 * b * y[5] - b * b * y[2]
        # haemodynamic drive: afferent (extrinsic) synaptic input rate to the region, cf.
        # Logothetis 2001 / Viswanathan & Freeman 2007: BOLD/CBV tracks synaptic input more than spiking
        syn = inp_det
        y = y + dt * np.stack([y[3], y[4], y[5], dy3, dy4, dy5])
        if u_in is not None:
            u = u_in(t)
        else:
            u = aS * u + (1 - aS) * np.matmul(M, u[..., None])[..., 0] + sS * rng.standard_normal((B, N))
        if t % record_every == 0 and t // record_every < out.shape[0]:
            out[t // record_every, ..., 0] = v
            out[t // record_every, ..., 1] = syn
    return out, (y, u)


# ---------------------------------------------------------------- hemodynamics / fUSI
def hrf(dt, length=30.0):
    """Canonical double-gamma HRF (Glover 1999 / SPM). CBV responses are similar or slightly faster."""
    from scipy.stats import gamma
    t = np.arange(0, length, dt)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0
    return h / h.sum()


def tsnr_contrast_free(depth_mm):
    """Assumed per-voxel tSNR of transcranial power Doppler vs depth from scalp (F2-like,
    conservative): 20 at <=20 mm, falling linearly to 5 at >=70 mm."""
    return np.interp(depth_mm, [20, 70], [20, 5])


# ---------------------------------------------------------------- shared assumptions
REST_CBV_STD = 3.0      # % resting CBV fluctuation per ROI (assumed; rodent fUSI ~2-5 %, Mace 2011, Osmanski 2014)
NEFF_ROI = 10           # effective independent voxels in an ROI average (spatially correlated speckle/noise)
FUS_FS = 2.0            # fUSI frame rate, Hz (compound power-Doppler frames; Mace 2011 used ~0.5-2 Hz)


def tsnr_mode(depth_mm, mode):
    t = tsnr_contrast_free(depth_mm)
    if mode == "contrast_free":
        return t
    if mode == "contrast":   # microbubble contrast: assumed x3 power-Doppler SNR (Errico 2016; Demene 2021), capped
        return np.minimum(3 * t, 60.0)
    raise ValueError(mode)
