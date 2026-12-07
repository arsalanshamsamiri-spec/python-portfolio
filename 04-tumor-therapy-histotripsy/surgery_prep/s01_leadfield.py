"""Step 1: lead fields for every 10-10 EEG electrode (5 mm radius gel contact) on ernie + tumour.
phi_i = potential for +1 A into electrode i and -1 A out of the reference (Iz).
Saves runs/surgery_prep/lf/phi_eeg.npy (n_el x n_nodes float32) + model npz."""
import time, numpy as np, fd_core as F
from scipy.spatial import cKDTree
from pathlib import Path
OUT = Path(__file__).parent / "lf"; OUT.mkdir(exist_ok=True)
m = F.load_model(); lab = m["lab"]
air = F.scalp_surface(lab); idx = np.argwhere(air); tree = cKDTree(idx)
E = F.electrode_positions(m)
centre = np.array(np.nonzero(lab > 0)).mean(1)
gel = np.zeros(lab.shape, bool); el = {}
for k, p in E.items():
    pts, c = F.place_electrode(lab, idx, tree, p, 5.0, centre); el[k] = pts; gel[tuple(pts.T)] = True
names = [k for k in E if k != "Iz"]
sig = F.conductivity(lab, gel)
s = F.Solver(sig)
PHI = np.zeros((len(names), len(s.nodes)), np.float32)
t0 = time.time()
for i, k in enumerate(names):
    x, it = s.solve(s.rhs([(el[k], 1.0), (el["Iz"], -1.0)]))
    PHI[i] = x
    print(i, k, it, f"{time.time()-t0:.0f}s", flush=True)
np.save(OUT / "phi_eeg.npy", PHI)
np.savez_compressed(OUT / "model_eeg.npz", lab=lab, gel=gel, nodes=s.nodes, names=np.array(names), tc=m["tc"],
                    centre=centre, **{"el_" + k: v for k, v in el.items()})
print("done", time.time() - t0)
