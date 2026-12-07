"""SONIC-EEG 500 kHz helmet as-is, in a 2D coronal slice through the shell centre.
Shell: radius 120 mm, elements every 10.5 mm (5.01 deg) from -75 to +75 deg from vertex, 10 mm flat faces aimed at centre
(v3.1 CAD: 594 elements, pitch 10.5 mm, 120 mm radius, 75 deg). Shell centre placed at ernie world (0,-10,20) mm."""
from f1_common import *
HC = np.array([0.0, -10.0, 20.0])
RH = 120.0
DXH = 0.3
XMIN, ZTOP = -128.0, HC[2] + 128.0
NXH, NYH = 540, 854            # rows (z, top->down, 162 mm), cols (x, 256 mm)
PHI = np.deg2rad(np.arange(-15, 16) * (10.5 / RH) * 180 / np.pi)   # 31 elements, +-75 deg
PHI = PHI[np.abs(PHI) <= np.deg2rad(75.5)]

def rc_of(xw, zw):
    return (ZTOP - zw) / DXH, (xw - XMIN) / DXH

def cut_coronal():
    lab = load_ernie()
    rows = np.arange(NXH); cols = np.arange(NYH)
    R, Cc = np.meshgrid(rows, cols, indexing="ij")
    xw = XMIN + Cc * DXH; zw = ZTOP - R * DXH
    P = np.stack([xw - OFF[0], np.full(xw.shape, HC[1] - OFF[1]), zw - OFF[2]])
    g = ndimage.map_coordinates(lab, P, order=0, mode="constant", cval=0)
    cm, rm, am = prop_maps_1mm(lab)
    c = ndimage.map_coordinates(cm, P, order=1, mode="constant", cval=1500)
    r = ndimage.map_coordinates(rm, P, order=1, mode="constant", cval=1000)
    a = ndimage.map_coordinates(am, P, order=1, mode="constant", cval=0.002)
    # below the shell rim (neck, body): keep as is; it is outside the imaging region
    return dict(label=g.astype(np.int16), c=c.astype(np.float32), rho=r.astype(np.float32), alpha=a.astype(np.float32))

def element_faces():
    """list of (rows, cols) integer grid points on each 10 mm flat face, and centre (x,z) world."""
    faces = []; centres = []
    for ph in PHI:
        cx, cz = HC[0] + RH * np.sin(ph), HC[2] + RH * np.cos(ph)
        tx, tz = np.cos(ph), -np.sin(ph)         # tangent
        s = np.linspace(-5, 5, 41)
        r, c = rc_of(cx + s * tx, cz + s * tz)
        pts = sorted(set(zip(np.round(r).astype(int), np.round(c).astype(int))))
        faces.append(np.array(pts)); centres.append((cx, cz))
    return faces, np.array(centres)

# scatterers: below the vertex (depth from scalp 20..80 mm) and one in the left temporal lobe
SCAT_H = {"v20": (0.0, 79.0), "v35": (0.0, 64.0), "v50": (0.0, 49.0), "v65": (0.0, 34.0), "v80": (0.0, 19.0),
          "t30": (-45.0, 30.0)}
