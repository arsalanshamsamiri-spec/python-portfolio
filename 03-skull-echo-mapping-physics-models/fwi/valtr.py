import sys, time, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
import tr
ids = sys.argv[1:]
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
ms = [medium(extend(load(i)["g"])) for i in ids]
t0 = time.time()
H = tr.transfer(*[T([x[k] for x in ms]) for k in range(3)])
print("sim", time.time() - t0)
for i, h in zip(ids, H):
    ph = -np.angle(h); ref = load(i)["oracle"]
    print(i, "phase err vs kWave oracle deg %.2f" % phase_err_deg(ph, ref), "pred eff of kwave oracle %.3f, naive %.3f" % (tr.pred_at_target(h, ref), tr.pred_at_target(h, m.naive_phases())))
