import sys, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
import solver2
from fwd import Echo
dev = sys.argv[1]; E = Echo(dev=dev)
T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)
c, rho, a = medium(load("p0")["g"])
w = np.ones_like(c)
for name, (cc, rr, aa) in {"full": (c, rho, a), "noabs": (c, rho, a * 0), "rho_only": (w * 1500, rho, w * .0022), "c_only": (c, w * 1000, w * .0022), "abs_only": (w*1500, w*1000, a)}.items():
    with torch.no_grad():
        r = E.raw(T(cc)[None], T(rr)[None], T(aa)[None], "bb0", nt=60).cpu().numpy()
    print(name, np.abs(r).max())
