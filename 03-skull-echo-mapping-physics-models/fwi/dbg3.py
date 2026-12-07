import sys, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
import solver, solver2
c, rho, a = medium(load("p0")["g"])
T = lambda x: torch.tensor(np.asarray(x, np.float32))[None]
S1 = solver.Solver(160, 256, "cpu"); S2 = solver2.Solver(160, 256, "cpu")
m1 = S1.medium(T(c), T(rho), T(a)); m2 = S2.medium(T(c), T(rho), T(a))
#: print(k, (m1[k] - m2[k]).abs().max().item(), m1[k].abs().max().item())
from fwd import PING_COLS, AR
rc = (np.full(len(PING_COLS), AR), PING_COLS)
sig = torch.tensor(np.sin(np.arange(60) * 0.2), dtype=torch.float32)
with torch.no_grad():
    for nt in [5, 10, 20, 40, 60]:
        r1 = S1.run(m1, rc, sig[None].repeat(66, 1)[:, :nt], rc, nt)
        r2 = S2.run(m2, rc, sig[:nt], rc)
        print(nt, r1.abs().max().item(), r2.abs().max().item())
from fwd import Echo
E = Echo(dev="cpu")
with torch.no_grad():
    r = E.raw(T(c), T(rho), T(a), "bb0", nt=60); print("echo", r.abs().max().item())
    r2 = S2.run(m2, rc, E.sig("bb0")[:60], rc); print("direct", r2.abs().max().item())
    print(E.S.dt, S2.dt, E.S.NX, E.S.NY)
