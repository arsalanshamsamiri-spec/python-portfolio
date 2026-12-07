import sys, time, numpy as np, torch
sys.path.insert(0, "fwi")
from fwdc import EchoC, coarsen
from model import Curves, NK
B = int(sys.argv[1]); seg = int(sys.argv[2])
E = EchoC(); M = Curves()
th = torch.zeros(B, 5, NK, device="mps"); th[:, 0] = 12; th[:, 1] = 4; th[:, 2] = 1.5; th[:, 3] = 3; th[:, 4] = 1.5
th.requires_grad_(True)
for it in range(2):
    t0 = time.time()
    c, rho, a = [coarsen(x, 2) for x in M.medium(th)]
    r = E.raw(c, rho, a, "bb0", seg=seg)
    loss = (r ** 2).sum(); loss.backward(); torch.mps.synchronize()
    print("B", B, "seg", seg, "time", time.time() - t0, "mem GB", torch.mps.driver_allocated_memory() / 1e9, th.grad.abs().sum().item(), flush=True)
