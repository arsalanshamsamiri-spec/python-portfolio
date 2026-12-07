"""Step 2: Optune-style transducer arrays (4 pads of 28.3 cm2 = 30 mm radius disc, NovoTTF label) on ernie.
Layouts: 'Optune standard' (F/B/L/R), and tumour-centred layouts found by putting each pad pair on the line
through the tumour (NovoTAL-like shifting), rotated in steps. Each layout: 2 directions, 1 A per direction
(results scale linearly; the device max is 2 A p-p = 0.707 A rms per direction, NovoTTF-100A label).
Saves per-layout tumour field stats and scalp heating."""
import numpy as np, json, fd_core as F
from scipy.spatial import cKDTree
from pathlib import Path
OUT = Path(__file__).parent / "lf"; OUT.mkdir(exist_ok=True)
m = F.load_model(); lab = m["lab"]; tc = m["tc"]
air = F.scalp_surface(lab); idx = np.argwhere(air); tree = cKDTree(idx)
E = F.electrode_positions(m)
centre = np.array(np.nonzero(lab > 0)).mean(1)
R_PAD = 30.0


def exit_point(d):
    d = np.asarray(d, float); d /= np.linalg.norm(d); p = tc.copy()
    for _ in range(400):
        q = p + 0.5 * d
        if lab[tuple(np.round(q).astype(int))] == 0 and lab[tuple(np.round(q + d).astype(int))] == 0:
            return q
        p = q
    return p


def rot(th, ph=0):
    c, s = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c2, s2 = np.cos(np.deg2rad(ph)), np.sin(np.deg2rad(ph))
    Rx = np.array([[1, 0, 0], [0, c2, -s2], [0, s2, c2]])
    return Rx @ Rz


layouts = {"Optune standard (AFz/Oz, T7/T8)": [E["AFz"], E["Oz"], E["T7"], E["T8"]]}
for th in (0, 30, 60):
    for ph in (0, 30):
        Rm = rot(th, ph)
        dx, dy = Rm @ [1, 0, 0], Rm @ [0, 1, 0]
        layouts[f"Tumour-centred rot{th} tilt{ph}"] = [exit_point(dy), exit_point(-dy), exit_point(-dx), exit_point(dx)]

body = lab > 0
res = {}
for name, P in layouts.items():
    gel = np.zeros(lab.shape, bool); pads = []
    for p in P:
        pts, c = F.place_electrode(lab, idx, tree, p, R_PAD, centre); pads.append(pts); gel[tuple(pts.T)] = True
    sig = F.conductivity(lab, gel); s = F.Solver(sig); dom = sig > 0
    Es = []
    for a, b in ((0, 1), (2, 3)):
        x, it = s.solve(s.rhs([(pads[a], 1.0), (pads[b], -1.0)]))
        Es.append(F.efield_flux(s.to_grid(x), sig))
    np.save(OUT / f"pads_{len(res)}_E.npy", np.stack(Es).astype(np.float16))
    np.save(OUT / f"pads_{len(res)}_gel.npy", gel)
    tum = (lab == F.LBL_ENH) | (lab == F.LBL_NEC)
    m1, m2 = [np.linalg.norm(e, axis=-1)[tum] for e in Es]
    I = 0.707
    lmi = np.minimum(m1, m2) * I / 100
    res[name] = dict(i=len(res), pad_pts=[len(p) for p in pads], mean_dir1_Vcm_per_A=float(m1.mean() / 100),
                     mean_dir2_Vcm_per_A=float(m2.mean() / 100), LMiFI_0707A_Vcm=float(lmi.mean()),
                     cov_ge1_0707A=float((lmi >= 1).mean()), centres=[list(map(float, p)) for p in P])
    print(name, json.dumps({k: v for k, v in res[name].items() if k != "centres"}), flush=True)
json.dump(res, open(OUT / "pads_summary.json", "w"), indent=1)
