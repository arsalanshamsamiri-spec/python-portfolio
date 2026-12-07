"""
thermal3d core: 3D Pennes bioheat model of ernie's head under the SONIC-EEG-Ablate v3.1 helmet.

Pieces
  build_model(stride)        ernie labels on a 1 mm (stride 1) or 2 mm (stride 2) grid, tumour, PTV, water/air
  ray_source(model, shift)   incoherent ray-traced acoustic power deposition from all 594 elements
                             (W/m^3 per (1 MPa element surface pressure)^2, CW)
  focal_kernel()             coherent focal-spot "effective volume" from the water Rayleigh field
  Solver                     finite-volume Pennes, explicit, chilled-water Robin boundary on the scalp

Physics (every number has a source or is labelled ASSUMPTION; see TISSUE below)
  rho c dT/dt = div(k grad T) - w rho_b c_b (T - 37) + q,     q = 2 alpha_abs I
  Water bath: degassed water at T_WATER (15 C default) touching the scalp inside the helmet cone,
  heat-transfer coefficient H_WATER (ASSUMPTION 500 W/m^2/K, forced convection of circulating water);
  outside the helmet cone the head is in air (25 C, h = 10 W/m^2/K, ASSUMPTION, natural convection).
  No metabolic heat (ASSUMPTION; deep brain baseline = 37 C arterial).
"""
from pathlib import Path
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.special import j1

CODE = Path("/home/user/work/sonic-eeg-code")
sys.path.insert(0, str(CODE / "ablate"))
import ablate_common as A  # noqa: E402

M2M = str(CODE / "m2m_ernie")
F_MHZ = 0.5
RHO_C_WATER = 1000 * 1500.0
RHO_CB = 1050 * 3617.0          # blood rho*c (IT'IS v4.1: 1050 kg/m3, 3617 J/kg/K)
T_ART = 37.0
LN05, LN025 = np.log(0.5), np.log(0.25)
H_WATER = 500.0                  # W/m^2/K  ASSUMPTION (circulating chilled water; 200-1000 typical forced conv.)
H_AIR, T_AIR = 10.0, 25.0        # ASSUMPTION
PTV_R = A.TUMOR_D_MM / 2 + A.MARGIN_MM   # 20 mm
R_CUT = 125.0

# Thermal: IT'IS Foundation tissue database v4.1 (Hasgall et al. 2022): density, heat capacity, thermal
# conductivity, perfusion (ml/min/kg -> 1/s via *rho/6e7).  Acoustic: Day 6 PROPS (c, rho, alpha dB/(MHz^1.5 cm)),
# the same table the k-Wave runs use.
#        label: (k W/m/K, rho kg/m3, cp J/kg/K, perfusion ml/min/kg)
THERM = {
    1: (0.48, 1041, 3583, 212.0),   # white matter
    2: (0.55, 1045, 3696, 763.0),   # grey matter
    3: (0.57, 1007, 4096, 0.0),     # CSF
    5: (0.37, 1109, 3391, 106.0),   # skin/scalp
    6: (0.59, 1005, 4047, 0.0),     # eye (vitreous)
    7: (0.32, 1908, 1313, 10.0),    # skull cortical
    8: (0.31, 1178, 2274, 30.0),    # skull cancellous
    9: (0.52, 1050, 3617, 10000.0), # blood (sinuses) ASSUMPTION: fast flow modelled as strong perfusion sink
    10: (0.49, 1090, 3421, 37.0),   # muscle
    20: (0.55, 1045, 3696, 763.0),  # tumour = grey matter (ASSUMPTION; GBM perfusion is heterogeneous)
}
BONE_L = (7, 8)
BRAIN_L = (1, 2, 3, 20)          # brain + CSF + tumour
SCALP_L = (5, 10)


def acoustic_tables():
    P = dict(A.day6().PROPS)
    P[20] = P[2]
    c = np.zeros(32); rho = np.zeros(32); al = np.zeros(32)
    for L, (ck, rk, ak) in P.items():
        c[L], rho[L], al[L] = ck, rk, ak * F_MHZ ** 1.5 * 100 / 8.686     # Np/m
    return c, rho, al


class Model:
    pass


def build_model(stride=2, verbose=True):
    """Labels on a grid of `stride` mm (index i <-> 1 mm voxel i*stride). Adds tumour (20)."""
    lab1, aff = A.load_ernie(M2M)
    tc = A.tumor_center(lab1)
    bc, hc = A.head_geometry(lab1)
    axis = A.nrm(tc - hc)
    lab1 = A.add_tumor(lab1, tc)
    m = Model()
    m.lab1, m.tc, m.hc, m.axis, m.s = lab1, tc, hc, axis, stride
    lab = lab1[::stride, ::stride, ::stride].copy()
    m.lab = lab
    m.shape = lab.shape
    idx = np.indices(lab.shape).astype(np.float32) * stride          # mm coords (1 mm voxel frame)
    m.xyz = idx
    r = np.sqrt(sum((idx[i] - tc[i]) ** 2 for i in range(3)))
    m.r_tc = r
    # exterior = label 0 connected to the box edge
    zero = lab == 0
    cc, _ = ndimage.label(zero)
    edge = np.unique(np.r_[cc[0].ravel(), cc[-1].ravel(), cc[:, 0].ravel(), cc[:, -1].ravel(), cc[:, :, 0].ravel(), cc[:, :, -1].ravel()])
    ext = np.isin(cc, edge[edge > 0])
    # water: exterior voxels inside the helmet cone (apex at the shell centre = tumour), within the shell
    d = np.stack([idx[i] - tc[i] for i in range(3)])
    cosang = np.tensordot(axis, d, axes=1) / np.maximum(r, 1e-6)
    m.water = ext & (r < A.SHELL_R_MM) & (cosang >= np.cos(np.deg2rad(A.SHELL_HALF_ANGLE + 5)))
    m.air = ext & ~m.water
    m.tissue = (lab > 0) & (r < R_CUT)     # far side of the head (>125 mm from the tumour) left out (adiabatic)
    m.ptv = m.tissue & (r <= PTV_R)
    m.tumor = lab == 20
    m.bone = np.isin(lab, BONE_L)
    m.brain = np.isin(lab, BRAIN_L)
    m.scalp = np.isin(lab, SCALP_L)
    m.offbrain = m.brain & (r > PTV_R + stride)     # off-target brain: > 1 voxel outside the PTV
    if verbose:
        print(f"model stride {stride} mm: grid {lab.shape}, tissue {m.tissue.sum()}, water {m.water.sum()}, "
              f"PTV {m.ptv.sum()} vox ({m.ptv.sum()*stride**3/1000:.1f} cm3), axis {axis.round(3)}")
    return m


# ------------------------------------------------------------------------------------------------
def ray_source(m, shift=(0, 0, 0), n_rays=1200, theta_max=40.0, h=0.5, bone_abs_frac=1.0, seed=0,
               return_stats=False):
    """Incoherent ray-traced CW power deposition, W/m^3 per (element surface pressure 1 MPa)^2.
    Each element (CAD v3.1 layout, faces aimed at shell centre = tumour + shift) emits n_rays straight
    rays sampled over its piston directivity (2 J1(x)/x)^2, x = k a sin(theta); ray power carries the
    element's radiated power p^2 pi a^2 / (2 rho c). Along each ray: power deposited = P (1-exp(-2 alpha h)),
    times bone_abs_frac in bone (1 = all attenuation is heat, conservative; ~0.5 = Pinton 2012 absorption
    share); intensity transmission 4 Z1 Z2/(Z1+Z2)^2 at every label change (reflections leave). No refraction.
    """
    cA, rhoA, alA = acoustic_tables()
    Z = cA * rhoA
    absf = np.ones(32); absf[[4, 7, 8]] = bone_abs_frac
    lab1 = m.lab1
    centre = m.tc + np.asarray(shift, float)
    pos, nrm_ = A.helmet_layout(m.axis)
    pos = pos + centre; nrm_ = nrm_
    ne = len(pos)
    rng = np.random.default_rng(seed)
    a = A.EL_D_MM / 2
    kk = 2 * np.pi / 3.0                           # 1/mm (water, 500 kHz)
    # directions on the cap theta<theta_max, Fibonacci, weighted by directivity
    nfib = n_rays
    i = np.arange(nfib) + 0.5
    cmin = np.cos(np.deg2rad(theta_max))
    ct = 1 - (1 - cmin) * i / nfib
    st = np.sqrt(1 - ct ** 2)
    ph = np.pi * (1 + 5 ** 0.5) * i
    x = kk * a * st
    D2 = np.where(x < 1e-6, 1.0, (2 * j1(x) / np.maximum(x, 1e-9)) ** 2)
    w = D2 / D2.sum()                               # fraction of element power per ray
    P_el = (1e6) ** 2 * np.pi * (a * 1e-3) ** 2 / (2 * RHO_C_WATER)   # W per element at 1 MPa
    local = np.c_[st * np.cos(ph), st * np.sin(ph), ct]
    # build all rays
    O = []; Dd = []; Pw = []
    for e in range(ne):
        n = nrm_[e]
        u = A.nrm(np.cross(n, [0.3, 0.5, 0.8])); v = np.cross(n, u)
        R = np.c_[u, v, n]
        rot = rng.uniform(0, 2 * np.pi)
        cr, sr = np.cos(rot), np.sin(rot)
        loc = local @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]).T
        Dd.append(loc @ R.T)
        rr = a * np.sqrt(rng.uniform(0, 1, nfib)); pp = rng.uniform(0, 2 * np.pi, nfib)
        O.append(pos[e] + (rr * np.cos(pp))[:, None] * u + (rr * np.sin(pp))[:, None] * v)
        Pw.append(w * P_el)
    O = np.concatenate(O); Dd = np.concatenate(Dd); Pw = np.concatenate(Pw)
    shp1 = np.array(lab1.shape)
    s = m.s
    vox_m3 = (s * 1e-3) ** 3
    dep = np.zeros(int(np.prod(m.shape)))
    lab_prev = np.zeros(len(O), np.int16)
    t = np.zeros(len(O))
    active = np.arange(len(O))
    been_in = np.zeros(len(O), bool)
    state = np.zeros(len(O), np.int8); cand = np.zeros(len(O), np.int8); run = np.zeros(len(O), np.int16)
    ZS, ZB = Z[5], Z[7]          # soft tissue (scalp) and cortical bone impedance
    stats = dict(P_total=Pw.sum(), P_bone=0.0, P_brain=0.0, P_scalp=0.0, P_reflect=0.0, P_ptv=0.0)
    ptv_flat = m.ptv.ravel()
    lab_s = m.lab.ravel()
    step = 0
    while len(active):
        t[active] += h
        p = O[active] + Dd[active] * t[active, None]
        iv = np.round(p).astype(np.int64)
        inside = np.all((iv >= 0) & (iv < shp1), axis=1)
        L = np.zeros(len(active), np.int16)
        L[inside] = lab1[iv[inside, 0], iv[inside, 1], iv[inside, 2]]
        # interface losses with hysteresis: a ray changes "class" (0 water/outside, 1 soft tissue, 2 bone) only
        # after 3 consecutive samples (1.5 mm) in the new class, so voxel staircases at grazing incidence do
        # not count as many interfaces. Transmission 4 Z1 Z2/(Z1+Z2)^2 is applied once per class change.
        cls = np.where(L == 0, 0, np.where(np.isin(L, (4, 7, 8)), 2, 1)).astype(np.int8)
        cur = state[active]
        same = cls == cand[active]
        run[active] = np.where(same, run[active] + 1, 1)
        cand[active] = cls
        sw = (cls != cur) & (run[active] >= 3)
        if sw.any():
            zc = np.array([Z[0], ZS, ZB])
            Z1, Z2 = zc[cur[sw]], zc[cls[sw]]
            tau = 4 * Z1 * Z2 / (Z1 + Z2) ** 2
            stats["P_reflect"] += (Pw[active[sw]] * (1 - tau)).sum()
            Pw[active[sw]] *= tau
            state[active[sw]] = cls[sw]
        lab_prev[active] = L
        been_in[active[inside]] = True
        al = alA[L]
        att = 1 - np.exp(-2 * al * h * 1e-3)
        dP = Pw[active] * att
        Pw[active] -= dP
        tis = inside & (L > 0)
        if tis.any():
            gi = np.round(p[tis] / s).astype(np.int64)
            gi = np.minimum(gi, np.array(m.shape) - 1)
            flat = np.ravel_multi_index(gi.T, m.shape)
            heat = dP[tis] * absf[L[tis]]
            np.add.at(dep, flat, heat)     # W
            Lt = L[tis]
            stats["P_bone"] += heat[np.isin(Lt, BONE_L)].sum()
            stats["P_brain"] += heat[np.isin(Lt, BRAIN_L)].sum()
            stats["P_scalp"] += heat[np.isin(Lt, SCALP_L)].sum()
            stats["P_ptv"] += heat[ptv_flat[flat]].sum()
        step += 1
        keep = (inside | ~been_in[active]) & (Pw[active] > 1e-4 * P_el * w.max()) & (t[active] < 320)
        # rays that leave the head into exterior after having been inside tissue keep marching (harmless)
        active = active[keep]
    q = dep.reshape(m.shape) / vox_m3
    q[~m.tissue] = 0
    if return_stats:
        return q, stats
    return q


def focal_kernel(sub=2, h=0.5):
    """Coherent focal spot of the helmet in water (Rayleigh, v3.1 layout). Returns
    V_eff = integral (|p|/|p_focus|)^2 dV in m^3 over a +-5 x +-5 x +-10 mm box, and the
    -6 dB (pressure) widths."""
    pos, _ = A.helmet_layout(np.array([0, 0, 1.0]))
    ax_ = np.arange(-5, 5 + h, h); az_ = np.arange(-10, 10 + h, h)
    X, Y, Zz = np.meshgrid(ax_, ax_, az_, indexing="ij")
    obs = np.c_[X.ravel(), Y.ravel(), Zz.ravel()]
    p = np.abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), obs, sub=sub))
    p0 = np.abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)), sub=sub))[0]
    rel2 = (p / p0) ** 2
    V = rel2.sum() * (h * 1e-3) ** 3
    return V, p0


def steer_gain(dists=(0, 5, 10, 15, 20, 25), sub=2):
    """Focal gain relative to the unsteered focus, for lateral and axial steering (helmet frame)."""
    pos, _ = A.helmet_layout(np.array([0, 0, 1.0]))
    g0 = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)), sub=sub)[0])
    out = []
    for d in dists:
        gl = abs(A.rayleigh_field(pos, A.EL_D_MM, np.array([d, 0, 0.]), np.array([[d, 0, 0.]]), sub=sub)[0]) / g0
        ga = abs(A.rayleigh_field(pos, A.EL_D_MM, np.array([0, 0, -d]), np.array([[0, 0, -d]]), sub=sub)[0]) / g0
        gu = abs(A.rayleigh_field(pos, A.EL_D_MM, np.array([0, 0, d]), np.array([[0, 0, d]]), sub=sub)[0]) / g0
        out.append((d, gl, ga, gu))
    return g0, np.array(out)


# ------------------------------------------------------------------------------------------------
class Solver:
    """Finite-volume Pennes on the tissue voxels of model m. dT/dt = (-K T + b + q)/rc."""

    def __init__(self, m, T_water=15.0, h_water=H_WATER, verbose=True):
        self.m = m
        s = m.s * 1e-3
        lab = m.lab
        tis = m.tissue
        nT = tis.sum()
        idmap = -np.ones(m.shape, np.int64); idmap[tis] = np.arange(nT)
        self.idmap = idmap
        kf = np.zeros(32); rc = np.zeros(32); wv = np.zeros(32)
        for L, (k, rho, cp, perf) in THERM.items():
            kf[L], rc[L], wv[L] = k, rho * cp, perf * rho / 6e7
        kv = kf[lab]
        self.rc = rc[lab][tis]
        diag = wv[lab][tis] * RHO_CB
        b = diag * T_ART
        rows, cols, vals = [], [], []
        for ax in range(3):
            sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
            sl0, sl1 = tuple(sl0), tuple(sl1)
            for (a_, b_) in ((sl0, sl1), (sl1, sl0)):
                ti, tj = tis[a_], tis[b_]
                ki, kj = kv[a_], kv[b_]
                # tissue-tissue faces
                both = ti & tj
                g = 2 * ki[both] * kj[both] / (ki[both] + kj[both]) / s ** 2
                ii = idmap[a_][both]; jj = idmap[b_][both]
                rows += [ii]; cols += [jj]; vals += [-g]
                np.add.at(diag, ii, g)
                # tissue-water / tissue-air faces (Robin)
                for msk, hh, Tb in ((m.water, h_water, T_water), (m.air, H_AIR, T_AIR)):
                    e = ti & msk[b_]
                    if e.any():
                        g = 1.0 / (s / (2 * ki[e]) + 1.0 / hh) / s
                        ii = idmap[a_][e]
                        np.add.at(diag, ii, g); np.add.at(b, ii, g * Tb)
        rows.append(np.arange(nT)); cols.append(np.arange(nT)); vals.append(diag)
        self.K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nT, nT))
        self.b = b
        self.nT = nT
        # explicit stability: dt < rc / diag
        self.dt_max = float((self.rc / diag).min())
        self.T_water = T_water
        # masks in unknown index space
        f = lambda M: M[tis]
        self.i_bone, self.i_brain, self.i_scalp = f(m.bone), f(m.brain), f(m.scalp)
        self.i_ptv, self.i_tumor, self.i_off = f(m.ptv), f(m.tumor), f(m.offbrain)
        self.r = m.r_tc[tis]
        if verbose:
            print(f"solver: {nT} unknowns, dt_max {self.dt_max:.2f} s, water {T_water} C, h {h_water}")
        self.T0 = self.steady(np.zeros(nT))

    def steady(self, q):
        from scipy.sparse.linalg import cg
        x0 = np.full(self.nT, 37.0) if not hasattr(self, "T0") else self.T0
        x, info = cg(self.K, self.b + q, x0=x0, rtol=1e-10, maxiter=20000)
        return x

    def vec(self, field):
        return field[self.m.tissue]

    def run(self, schedule, dt=None, record_every=10.0, cem_mask=None, stop=None, full=False):
        """schedule: list of (duration_s, q_vector W/m^3 on unknowns or None for off).
        Returns dict with time traces and max-T / CEM43 fields."""
        dt = dt or 0.8 * self.dt_max
        T = self.T0.copy()
        Tmax = T.copy()
        cem = np.zeros(self.nT)
        inv = 1.0 / self.rc
        tr = dict(t=[], skull=[], scalp=[], tumor_mean=[], ptv_min_cem=[], off=[], ptv_max=[])
        t = 0.0; next_rec = 0.0
        def rec():
            tr["t"].append(t); tr["skull"].append(T[self.i_bone].max()); tr["scalp"].append(T[self.i_scalp].max())
            tr["tumor_mean"].append(T[self.i_tumor].mean()); tr["ptv_max"].append(T[self.i_ptv].max())
            tr["off"].append(T[self.i_off].max()); tr["ptv_min_cem"].append(cem[self.i_ptv].min())
        stopped_at = None
        for dur, q in schedule:
            n = max(1, int(np.ceil(dur / dt))); d = dur / n
            for _ in range(n):
                rhs = self.b - self.K @ T
                if q is not None:
                    rhs += q
                T += d * inv * rhs
                np.maximum(Tmax, T, out=Tmax)
                cem += d / 60 * np.exp(np.where(T >= 43, LN05, LN025) * (43 - T))
                t += d
                if t >= next_rec:
                    rec(); next_rec += record_every
                if stop is not None and stop(T, cem):
                    stopped_at = t
                    break
            if stopped_at is not None:
                break
        rec()
        out = dict(trace={k: np.array(v) for k, v in tr.items()}, t_end=t, stopped_at=stopped_at,
                   skull_peak=Tmax[self.i_bone].max(), skull_rise=(Tmax - self.T0)[self.i_bone].max(),
                   scalp_peak=Tmax[self.i_scalp].max(), off_peak=Tmax[self.i_off].max(),
                   off_rise=(Tmax - self.T0)[self.i_off].max(),
                   nonptv_rise=(Tmax - self.T0)[~self.i_ptv].max(),
                   off_cem=cem[self.i_off].max(), skull_cem=cem[self.i_bone].max(),
                   scalp_cem=cem[self.i_scalp].max(),
                   ptv_cem_min=cem[self.i_ptv].min(), tumor_cem_min=cem[self.i_tumor].min(),
                   ptv_frac240=(cem[self.i_ptv] >= 240).mean())
        if full:
            out["Tmax"] = Tmax; out["cem"] = cem; out["T_final"] = T
        return out

    def to_grid(self, v, fill=np.nan):
        g = np.full(self.m.shape, fill, float); g[self.m.tissue] = v; return g
