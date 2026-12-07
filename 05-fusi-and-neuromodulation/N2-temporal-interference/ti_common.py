"""Shared helpers for N2 TI analysis: load lead field, ROIs from MNI coords, TI envelope formula."""
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

M2M = "/home/user/ernie/m2m_ernie"
DATA = "/home/user/work/N2-temporal-interference/data"

# MNI coordinates (mm) of targets (left hemisphere; Violante 2023 L hippocampus, Wessel 2023 L striatum)
TARGETS = {
    "hippocampus": (-28, -22, -14),  # L hippocampal body/head, Harvard-Oxford atlas centre
    "putamen":     (-25, 2, 2),      # L putamen (striatum), Wessel 2023 target region
    "thalamus":    (-11, -18, 7),    # L thalamus
    "amygdala":    (-23, -5, -18),   # L amygdala (basolateral)
    "M1_hand":     (-37, -21, 58),   # L hand knob (Yousry 1997 / Mayka 2006)
}
ROI_R = 5.0  # mm sphere radius

def mni2ernie(xyz):
    d = nib.load(f"{M2M}/toMNI/MNI2Conform_nonl.nii.gz")
    f = np.asarray(d.dataobj)
    v = np.linalg.inv(d.affine) @ np.r_[xyz, 1]
    return np.array([map_coordinates(f[..., k], v[:3, None], order=1)[0] for k in range(3)])

def load_lf(tag=""):
    z = np.load(f"{DATA}/leadfield{tag}.npz")
    return {k: z[k] for k in z.files}

def setup(lf):
    lab, A = lf["lab"], lf["affine"]
    bidx = lf["bidx"]
    world = bidx @ A[:3, :3].T + A[:3, 3]
    labs = lab[tuple(bidx.T)]
    # cortex = GM within 6 mm of the outer surface of the filled intracranial mask
    intra = ndi.binary_fill_holes(np.isin(lab, [1, 2, 3]))
    depth = ndi.distance_transform_edt(intra) * 2.0
    dep = depth[tuple(bidx.T)]
    cortex = (labs == 2) & (dep <= 6.0)
    rois, centres = {}, {}
    for k, m in TARGETS.items():
        c = mni2ernie(np.array(m, float)); centres[k] = c
        r = np.linalg.norm(world - c, axis=1) <= ROI_R
        if k == "M1_hand": r &= labs == 2
        rois[k] = r
    return dict(world=world, labs=labs, cortex=cortex, depth=dep, rois=rois, centres=centres)

def pair_field(E, a, b, I=1.0):
    """field (V/m) for current I (mA) injected at electrode a, removed at b."""
    return I * (E[a] - E[b])

def ti_envelope(E1, E2):
    """Grossman 2017 max envelope modulation amplitude (over all directions), arrays (...,3)."""
    E1 = E1.astype(np.float64); E2 = E2.astype(np.float64)
    flip = (E1 * E2).sum(-1) < 0
    E2 = np.where(flip[..., None], -E2, E2)
    n1, n2 = np.linalg.norm(E1, axis=-1), np.linalg.norm(E2, axis=-1)
    sw = n2 > n1
    Ea = np.where(sw[..., None], E2, E1); Eb = np.where(sw[..., None], E1, E2)
    na, nb = np.maximum(n1, n2), np.minimum(n1, n2)
    cosa = (Ea * Eb).sum(-1) / (na * nb + 1e-30)
    d = Ea - Eb
    cr = np.linalg.norm(np.cross(Eb, d), axis=-1) / (np.linalg.norm(d, axis=-1) + 1e-30)
    return np.where(nb < na * cosa, 2 * nb, 2 * cr)
