"""
fd_core.py - quasi-static volume-conductor solver on ernie's tissue labels (surgery_prep agent).

Finite-volume (7-point) discretisation of  div(sigma grad phi) = -q  on a 2 mm voxel grid,
with current injected through gel voxels that sit on the scalp under each electrode.
Insulating (Neumann) boundary everywhere else (air). One node is grounded to remove the null space.
Solved with pyamg smoothed-aggregation preconditioned CG (rtol 1e-8).

Quasi-static is valid at 200 kHz: head size (0.2 m) << wavelength in tissue (~ metres), and
the conduction current dominates displacement current for the conductivities used
(omega*eps/sigma ~ 0.1 for brain at 200 kHz; assumption: permittivity ignored, as in Wenger et al. 2015,
Korshoej et al. 2016 TTFields models).

Axis convention (same as ablate_common): 0 = left->right, 1 = back->front, 2 = bottom->top.
"""
import os, sys, csv
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

CODE = Path("/home/user/work/sonic-eeg-code")
sys.path.insert(0, str(CODE / "ablate"))
import ablate_common as A  # noqa: E402

H_MM = 2.0
# --- conductivities at ~200 kHz, S/m ---------------------------------------------------------------
# Baseline = SimNIBS standard values (Thielscher/Wenger; used for TTFields by Korshoej et al. 2016,
# Wenger et al. 2015). They are low-frequency values; the 200 kHz change is modest for these models
# (assumption; Wenger 2015 found field sensitivity mainly to skull/CSF/tumour values).
SIGMA = dict(A.SIGMA)          # 1 WM .126, 2 GM .275, 3 CSF 1.654, 5 scalp .465, 6 eye .5, 7 compact bone .008,
                               # 8 spongy bone .025, 9 blood .6, 10 muscle .16
SIGMA[4] = 0.010
SIGMA_TUMOR_ENH = 0.24         # enhancing rim (Korshoej et al. 2016 PLoS ONE TTFields model)
SIGMA_NECROTIC = 1.0           # necrotic core (same source)
SIGMA_GEL = 1.0                # hydrogel under electrodes (assumption, 0.5-2 S/m typical)
LBL_ENH, LBL_NEC, LBL_GEL = 20, 21, 30
TUMOR_D_MM = 30.0
NECROTIC_D_MM = 15.0           # assumption: necrotic core half the diameter (~12 % of volume)

ELEC_CSV = CODE / "m2m_ernie/eeg_positions/EEG10-10_UI_Jurak_2007.csv"
# The 14 electrodes that pass through the v3.1 helmet shell (CAD README: "14 electrodes pass through the
# shell"). Which 14 is not written down, so we use the classic 10-20 set minus the midline (assumption).
HELMET14 = ["Fp1", "Fp2", "F7", "F3", "F4", "F8", "T7", "C3", "C4", "T8", "P7", "P3", "P4", "P8"]
# Note: P7/P8 used instead of O1/O2 so the set is the 14 lateral 10-20 sites inside the 75 deg cap.


def downsample_labels(lab, f=2):
    """Majority vote in f x f x f blocks (bone wins ties so the thin skull stays closed)."""
    sx, sy, sz = (np.array(lab.shape) // f) * f
    b = lab[:sx, :sy, :sz].reshape(sx // f, f, sy // f, f, sz // f, f).transpose(0, 2, 4, 1, 3, 5).reshape(
        sx // f, sy // f, sz // f, f ** 3)
    labels = np.unique(lab)
    counts = np.stack([(b == l).sum(-1) for l in labels], -1).astype(np.int16)
    # bias: bone (7, 8) gets +1 so a block that is half bone stays bone (keeps skull watertight)
    for j, l in enumerate(labels):
        if l in (7, 8):
            counts[..., j] += 1
    out = labels[np.argmax(counts, -1)].astype(np.int16)
    return out


def seal_skull(lab):
    """Brain/CSF voxels that touch scalp directly (holes from segmentation/2 mm voting; SimNIBS meshes keep the
    skull closed) become compact bone, so current cannot leak through artificial gaps. Repeated until closed."""
    lab = lab.copy()
    for _ in range(3):
        sc = lab == 5; nb = np.zeros_like(sc)
        for ax in range(3):
            for s in (1, -1):
                nb |= np.roll(sc, s, ax)
        bad = np.isin(lab, [1, 2, 3]) & nb
        if not bad.any():
            break
        lab[bad] = 7
    return lab


def load_model(tumor=True, nec_d=NECROTIC_D_MM, tumor_d=TUMOR_D_MM, lesion_d=0.0, lesion_label=22):
    lab1, aff = A.load_ernie(str(CODE / "m2m_ernie"))
    tc1 = A.tumor_center(lab1)
    lab = downsample_labels(lab1, 2)
    lab = seal_skull(lab)
    tc = (tc1 - 0.5) / 2.0                                    # 2 mm voxel coords
    if tumor:
        lab = A.add_tumor(lab, tc, d_mm=tumor_d / H_MM, label=LBL_ENH)
        lab = A.add_tumor(lab, tc, d_mm=nec_d / H_MM, label=LBL_NEC) if nec_d > 0 else lab
        # add_tumor only replaces brain/CSF labels, so for the core run it on a mask of the tumour
        g = np.indices(lab.shape).reshape(3, -1).T
        r = np.linalg.norm(g - tc, axis=1).reshape(lab.shape) * H_MM
        tum = (lab == LBL_ENH) | (lab == LBL_NEC)
        lab[tum & (r <= nec_d / 2)] = LBL_NEC
        if lesion_d > 0:
            lab[tum & (r <= lesion_d / 2)] = lesion_label
    return dict(lab=lab, aff1=aff, tc=tc, tc1=tc1)


def electrode_positions(m):
    """10-10 electrode positions (2 mm voxel coords), keyed by name."""
    inv = np.linalg.inv(m["aff1"])
    out = {}
    for row in csv.reader(open(ELEC_CSV)):
        if not row or row[0].strip() != "Electrode":
            continue
        v = inv @ np.r_[np.array(row[1:4], float), 1.0]
        out.setdefault(row[4].strip(), (v[:3] - 0.5) / 2.0)
    return out


def scalp_surface(lab):
    """Air voxels that touch the head (where gel goes), and head voxels that touch air."""
    head = lab > 0
    nb = np.zeros_like(head)
    for ax in range(3):
        for s in (1, -1):
            nb |= np.roll(head, s, ax)
    air_touch = nb & ~head
    return air_touch


def place_electrode(lab, air_touch_idx, tree, p, radius_mm, centre):
    """Gel voxels for an electrode of radius `radius_mm` centred at the scalp point nearest to p.
    Uses geodesic-ish selection: air-touching voxels within radius of the contact point and on the
    same side of the head (dot product with outward normal > 0.6)."""
    _, i0 = tree.query(p)
    c = air_touch_idx[i0]
    nrm = (c - centre); nrm /= np.linalg.norm(nrm)
    idx = tree.query_ball_point(c, radius_mm / H_MM + 0.5)
    pts = air_touch_idx[idx]
    d = pts - centre; d /= np.linalg.norm(d, axis=1)[:, None]
    pts = pts[d @ nrm > 0.6]
    return pts, c


def conductivity(lab, gel_mask=None, overrides=None):
    s = dict(SIGMA); s[LBL_ENH] = SIGMA_TUMOR_ENH; s[LBL_NEC] = SIGMA_NECROTIC; s[LBL_GEL] = SIGMA_GEL
    s[22] = A.SIGMA_LESION
    if overrides:
        s.update(overrides)
    sig = np.zeros(lab.shape, np.float64)
    for k, v in s.items():
        sig[lab == k] = v
    if gel_mask is not None:
        sig[gel_mask] = s[LBL_GEL]
    return sig


def assemble(sig):
    """Conductance matrix (S) of the 7-point finite-volume scheme. Returns (K, node_index_grid, nodes)."""
    dom = sig > 0
    nid = -np.ones(sig.shape, np.int64)
    nodes = np.flatnonzero(dom.ravel())
    nid.ravel()[nodes] = np.arange(len(nodes))
    h = H_MM * 1e-3
    rows, cols, vals = [], [], []
    for ax in range(3):
        sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, -1); sl_b[ax] = slice(1, None)
        s1 = sig[tuple(sl_a)]; s2 = sig[tuple(sl_b)]
        both = (s1 > 0) & (s2 > 0)
        g = 2 * s1[both] * s2[both] / (s1[both] + s2[both]) * h     # sigma_harm * area / length
        i = nid[tuple(sl_a)][both]; j = nid[tuple(sl_b)][both]
        rows += [i, j]; cols += [j, i]; vals += [-g, -g]
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    n = len(nodes)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    diag = -np.asarray(K.sum(1)).ravel()
    K = K + sp.diags(diag)
    return K.tocsr(), nid, nodes


class Solver:
    def __init__(self, sig, ground_node=None):
        import pyamg
        self.K, self.nid, self.nodes = assemble(sig)
        n = self.K.shape[0]
        self.g = ground_node if ground_node is not None else 0
        # ground: replace row/col g by identity
        K = self.K.tolil()
        K[self.g, :] = 0; K[:, self.g] = 0; K[self.g, self.g] = 1.0
        self.Kg = K.tocsr()
        self.ml = pyamg.smoothed_aggregation_solver(self.Kg, symmetry="symmetric", max_coarse=500)
        self.shape = sig.shape

    def solve(self, b, tol=1e-8):
        b = b.copy(); b[self.g] = 0.0
        res = []
        x = self.ml.solve(b, tol=tol, accel="cg", maxiter=300, residuals=res)
        return x, len(res)

    def rhs(self, inject):
        """inject: list of (voxel_idx_array Nx3, current A). Current spread evenly over the gel voxels."""
        b = np.zeros(self.K.shape[0])
        for pts, I in inject:
            ids = self.nid[tuple(pts.T)]
            ids = ids[ids >= 0]
            b[ids] += I / len(ids)
        return b

    def to_grid(self, x):
        out = np.zeros(self.shape, np.float32)
        out.ravel()[self.nodes] = x
        return out


def efield(phi, dom):
    """E = -grad(phi) in V/m on the grid (central differences; one-sided at the domain edge)."""
    h = H_MM * 1e-3
    E = np.zeros(phi.shape + (3,), np.float32)
    for ax in range(3):
        fwd = np.roll(phi, -1, ax); bwd = np.roll(phi, 1, ax)
        df = np.roll(dom, -1, ax); db = np.roll(dom, 1, ax)
        g = np.where(df & db, (fwd - bwd) / (2 * h), np.where(df, (fwd - phi) / h, np.where(db, (phi - bwd) / h, 0)))
        E[..., ax] = -g
    E[~dom] = 0
    return E


# ------------------------------- Pennes bioheat (steady state) -------------------------------------
# k (W/m/K) and perfusion w (1/s, volumetric) from the IT'IS tissue database v4.1 (perfusion converted from
# ml/min/kg with tissue density). Blood-vessel label: perfusion 0.05 1/s (assumption, stands in for flow).
THERM = {  # label: (k, w)
    1: (0.48, 0.0037), 2: (0.55, 0.0133), 3: (0.57, 0.0), 4: (0.32, 0.0003), 5: (0.37, 0.00196),
    6: (0.59, 0.0), 7: (0.32, 0.00032), 8: (0.31, 0.00059), 9: (0.52, 0.05), 10: (0.49, 0.00067),
    20: (0.50, 0.005), 21: (0.55, 0.0), 22: (0.55, 0.0), 30: (0.60, 0.0)}
RHO_C_BLOOD = 1050 * 3617.0


def pennes_dT(lab, gel, Q, h_conv=10.0, h_mask=None):
    """Steady temperature rise (K) for heat source Q (W/m^3) on the grid.
    Robin boundary to ambient at the outer surface with coefficient h_conv (W/m^2/K); h_mask can give a
    per-voxel coefficient array. The rise is relative to the unheated steady state (linear problem)."""
    labx = lab.copy(); labx[gel] = 30
    dom = labx > 0
    k = np.zeros(lab.shape); w = np.zeros(lab.shape)
    for l, (kk, ww) in THERM.items():
        k[labx == l] = kk; w[labx == l] = ww
    K, nid, nodes = assemble(np.where(dom, k, 0.0))
    h = H_MM * 1e-3
    diag = w.ravel()[nodes] * RHO_C_BLOOD * h ** 3
    # boundary faces to air
    nface = np.zeros(lab.shape)
    for ax in range(3):
        for s in (1, -1):
            nface += dom & ~np.roll(dom, s, ax)
    hc = h_conv if h_mask is None else h_mask
    diag = diag + (nface * hc * h ** 2).ravel()[nodes] if np.ndim(hc) else diag + nface.ravel()[nodes] * hc * h ** 2
    M = (K + sp.diags(diag)).tocsr()
    import pyamg
    ml = pyamg.smoothed_aggregation_solver(M, symmetry="symmetric", max_coarse=500)
    b = Q.ravel()[nodes] * h ** 3
    x = ml.solve(b, tol=1e-8, accel="cg", maxiter=400)
    out = np.zeros(lab.shape, np.float32); out.ravel()[nodes] = x
    return out


def efield_flux(phi, sig):
    """Flux-consistent E (V/m): face current densities J = -sigma_harm * dphi/h, averaged over the two faces
    of each voxel per axis, divided by the voxel's own conductivity. Avoids the artefact of central
    differences across a conductivity jump (e.g. CSF next to skull), which over-estimates E in the
    high-conductivity voxel."""
    h = H_MM * 1e-3
    E = np.zeros(phi.shape + (3,), np.float32)
    s0 = np.where(sig > 0, sig, 1.0)
    for ax in range(3):
        sp_ = np.roll(sig, -1, ax); sm = np.roll(sig, 1, ax)
        gp = np.where((sig > 0) & (sp_ > 0), 2 * sig * sp_ / np.maximum(sig + sp_, 1e-12), 0)
        gm = np.where((sig > 0) & (sm > 0), 2 * sig * sm / np.maximum(sig + sm, 1e-12), 0)
        Jp = -gp * (np.roll(phi, -1, ax) - phi) / h
        Jm = -gm * (phi - np.roll(phi, 1, ax)) / h
        n = (gp > 0).astype(np.float32) + (gm > 0)
        E[..., ax] = (Jp + Jm) / np.maximum(n, 1) / s0
    E[sig <= 0] = 0
    return E


def efield_flux_op(mask, sig, nid, n_nodes):
    """Sparse operator phi(nodes) -> E (3*nv) at voxels in mask, same scheme as efield_flux."""
    v = np.argwhere(mask); nv = len(v); rows, cols, vals = [], [], []
    h = H_MM * 1e-3
    s0 = sig[tuple(v.T)]; i0 = nid[tuple(v.T)]
    for ax in range(3):
        e = np.zeros(3, int); e[ax] = 1
        sp_ = sig[tuple((v + e).T)]; sm = sig[tuple((v - e).T)]
        ip = nid[tuple((v + e).T)]; im = nid[tuple((v - e).T)]
        gp = np.where(sp_ > 0, 2 * s0 * sp_ / (s0 + sp_ + 1e-12), 0); gm = np.where(sm > 0, 2 * s0 * sm / (s0 + sm + 1e-12), 0)
        n = np.maximum((gp > 0).astype(float) + (gm > 0), 1)
        r = np.arange(nv) * 3 + ax
        cp = -gp / h / n / s0; cm = -gm / h / n / s0        # E = cp*(phi+ - phi0) + cm*(phi0 - phi-)
        okp = gp > 0; okm = gm > 0
        rows += [r[okp], r[okp], r[okm], r[okm]]
        cols += [ip[okp], i0[okp], i0[okm], im[okm]]
        vals += [cp[okp], -cp[okp], cm[okm], -cm[okm]]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, n_nodes))
