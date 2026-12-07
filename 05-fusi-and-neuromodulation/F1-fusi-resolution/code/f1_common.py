"""F1 common: ernie slice cutting, tissue properties, k-Wave run helpers."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage

M2M = "/home/user/ernie/m2m_ernie"
WORK = Path("/home/user/work/F1")
DATA = WORK / "data"; DATA.mkdir(exist_ok=True)
OUT = WORK / "out"; OUT.mkdir(exist_ok=True)

# label -> (c m/s, rho kg/m3, alpha dB/(MHz^1.5 cm)); alpha_power 1.5 everywhere (project convention, Day 4/6)
# brain alpha chosen so 0.49*1.5^1.5 = 0.9 dB/cm at 1.5 MHz = 0.6 dB/cm/MHz (Duck 1990 / Goss 1978 typical)
# bone values = project Day 4/6 values (compact 2800 m/s, 1850 kg/m3; spongy 2300 m/s); 8 dB/(MHz^1.5 cm) means
# 8 dB/cm at 1 MHz, 31.6 dB/cm at 2.5 MHz (range of Fry & Barger 1978, Pinton et al. 2012 total attenuation).
PROPS = {
    0: (1500, 1000, 0.002),   # coupling gel / water
    1: (1546, 1046, 0.49), 2: (1546, 1046, 0.49), 3: (1504, 1007, 0.002),
    4: (2800, 1850, 8.0), 5: (1610, 1090, 0.8), 6: (1532, 1010, 0.1),
    7: (2800, 1850, 8.0), 8: (2300, 1700, 8.0), 9: (1578, 1050, 0.2), 10: (1588, 1090, 0.8),
}
BRAIN_PROP = (1546, 1046, 0.49)
ALPHA_POWER = 1.5
BONE = [4, 7, 8]
OFF = np.array([-99.737, -100.8125, -143.642])   # world mm -> voxel index: v = w - OFF (RAS canonical, 1 mm)

# view definitions: plane through ernie, beam direction u (3D unit), lateral direction v (3D unit), centre (world mm)
VIEWS = {
    # left temporal squama, ~10 mm above the zygomatic arch, just in front of the ear (thinnest bone, 2-3 mm)
    "temporal":  dict(centre=(-60.0, 12.0, -3.0), u=(1, 0, 0), v=(0, 1, 0)),
    # occipital, 20 mm right of midline (avoid sinus/falx), ~Oz level +5 mm
    "occipital": dict(centre=(20.0, -60.0, 15.0), u=(0, 1, 0), v=(1, 0, 0)),
    # frontal, 25 mm right of midline, above the frontal sinus
    "frontal":   dict(centre=(25.0, 60.0, 40.0), u=(0, -1, 0), v=(1, 0, 0)),
    # v4 CAD left fUSI row-column array: fsaverage centre (-81.24,-13.98,-21.16) -> ernie (-76.5, 14.4, -0.1) via
    # toMNI/MNI2Conform_nonl; beam = -(CAD outward normal); 6 mm hydrogel pad
    "cad_temporal": dict(centre=(-60.0, 14.4 - 16.5 * 0.1459 / 0.9866, -0.1 + 16.5 * 0.0737 / 0.9866),
                         u=(0.9866, -0.1459, 0.0737), v=None, gap=6.0),
}

_lab = None
def load_ernie():
    global _lab
    if _lab is None:
        img = nib.as_closest_canonical(nib.load(f"{M2M}/final_tissues.nii.gz"))
        _lab = np.asarray(img.dataobj).squeeze().astype(np.int16)
    return _lab


def prop_maps_1mm(lab):
    c = np.zeros(lab.shape, np.float32); r = np.zeros_like(c); a = np.zeros_like(c)
    for k, (ck, rk, ak) in PROPS.items():
        m = lab == k; c[m] = ck; r[m] = rk; a[m] = ak
    return c, r, a


def cut_view(view, dx_mm, nx, ny, row0=10, gap_mm=1.0, half_ap_mm=12.0):
    """Sample a 2D plane: rows = depth along u starting at the array row, cols = lateral along v.
    Returns label map (nearest) and smooth c, rho, alpha maps (linear interp of 1 mm property maps)."""
    lab = load_ernie()
    V = VIEWS[view]
    u = np.array(V["u"], float); u /= np.linalg.norm(u)
    if V.get("v") is None:
        v = np.cross(u, [0, 0, 1.0]); v /= np.linalg.norm(v)
    else:
        v = np.array(V["v"], float)
    gap_mm = V.get("gap", gap_mm)
    centre = np.array(V["centre"], float) - OFF          # voxel coords
    rows = (np.arange(nx) - row0) * dx_mm
    cols = (np.arange(ny) - ny // 2) * dx_mm

    def coords(origin):
        P = origin[:, None, None] + u[:, None, None] * rows[None, :, None] + v[:, None, None] * cols[None, None, :]
        return P

    origin = centre - u * 80.0
    g = ndimage.map_coordinates(lab, coords(origin), order=0, mode="constant", cval=0)
    hc = int(round(half_ap_mm / dx_mm))
    ap = g[:, ny // 2 - hc: ny // 2 + hc] > 0
    first = np.argmax(ap, axis=0)[ap.any(0)].min()
    shift = (first - row0) * dx_mm - gap_mm
    origin = origin + u * shift
    P = coords(origin)
    g = ndimage.map_coordinates(lab, P, order=0, mode="constant", cval=0)
    cm, rm, am = prop_maps_1mm(lab)
    c = ndimage.map_coordinates(cm, P, order=1, mode="constant", cval=1500)
    r = ndimage.map_coordinates(rm, P, order=1, mode="constant", cval=1000)
    a = ndimage.map_coordinates(am, P, order=1, mode="constant", cval=0.002)
    # anything outside head stays coupling medium; make sure air-filled sinus (label 0 inside head) is not used
    return dict(label=g.astype(np.int16), c=c.astype(np.float32), rho=r.astype(np.float32),
                alpha=a.astype(np.float32), origin_vox=origin, u=u, v=v, dx_mm=dx_mm, row0=row0)


def noskull(sl):
    """Same slice with scalp/muscle/bone replaced by brain (ideal acoustic window, like a craniotomy)."""
    g = sl["label"]
    c, r, a = sl["c"].copy(), sl["rho"].copy(), sl["alpha"].copy()
    head = ndimage.binary_fill_holes(g > 0)
    # soft-tissue/bone and any partial-volume ramp near them -> brain
    m = head & ~np.isin(g, [1, 2, 3, 9])
    m = ndimage.binary_dilation(m, iterations=int(np.ceil(1.2 / sl["dx_mm"]))) & head
    c[m], r[m], a[m] = BRAIN_PROP
    return dict(sl, c=c, rho=r, alpha=a)


GRIDS = {
    # dedicated imaging module sims: broadband pulse 0.4-3.3 MHz, dx 0.15 mm (>=3 points/wavelength at 3.3 MHz)
    "hf": dict(dx_mm=0.15, nx=600, ny=392, fpk=1.5e6),
    # helmet element sims: 500 kHz band, dx 0.25 mm, wide lateral domain for the 10.5 mm pitch elements
    "lf": dict(dx_mm=0.25, nx=360, ny=472, fpk=0.5e6),
}
DEPTHS_MM = [20, 35, 50, 65, 80]


def src_pulse(t, fpk):
    """First derivative of a Gaussian, spectrum peak at fpk (broadband)."""
    sig = 1.0 / (2 * np.pi * fpk)
    t0 = 6 * sig
    tt = t - t0
    return -tt / sig * np.exp(-tt ** 2 / (2 * sig ** 2)), t0
