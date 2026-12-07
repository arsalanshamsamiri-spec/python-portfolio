import sys, os, numpy as np, torch
os.environ.setdefault("NC", "3")
sys.path.insert(0, "fwi")
from common import *
from model import Curves
from peq import true_peq
M = Curves("cpu", 3)
d = np.load(sys.argv[1], allow_pickle=True)
for k in ["theta0", "theta"]:
    est = M.layers64(torch.tensor(d[k], dtype=torch.float32), m.ELEM_COLS)
    e_out, e_eq, e_peq = [], [], []
    for n, e in zip(d["names"], est):
        g = get_slice(int(n[1:4]), int(n[6:])); t = m.true_layers(g)
        e_out.append(np.abs(e[:, 0] + e[:, 1] - t[:, 0] - t[:, 1]).mean()); e_eq.append((e[:, 3] - t[:, 3]).mean()); e_peq.append(np.abs(e[:, 3] - t[:, 3]).mean())
    print(k, "outer MAE", np.round(e_out, 2), "\n  equiv bias", np.round(e_eq, 2), "\n  equiv MAE", np.round(e_peq, 2), "mean %.2f" % np.mean(e_peq))
