import sys, time; sys.path.insert(0, "gpu_synth")
from common import *
import torch, gtools as G
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
d = load("p1"); g = d["g"]
c, rho, a = medium(g)
E = G.Echo(sub=2)
for nm, aa in (("noabs", a * 0), ("abs", a)):
    r = E.raw_nograd(T([c]), T([rho]), T([aa]), "bb0", ).cpu().numpy()
    fin = np.isfinite(r).all(-2)[0]; print(nm, "first nonfinite t", np.argmin(fin) if not fin.all() else None, np.nanmax(np.abs(r)), flush=True)
