import sys, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
import solver2
c, rho, a = medium(load("p0")["g"])
res = {}
for dev in ["cpu", "mps"]:
    T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)[None]
    S = solver2.Solver(160, 256, dev); med = S.medium(T(c), T(rho), T(a))
    res[dev] = {k: v.cpu() for k, v in med.items()}
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, S.NX, S.NY, generator=g).to(dev)
    W = torch.fft.fft2(torch.complex(x * med["rho"], x))
    res[dev]["W"] = W.cpu()
    res[dev]["negk"] = S.negk(W).cpu()
    ab = torch.fft.ifft2(S.na * W + S.nb * S.negk(W).conj_physical())
    res[dev]["ab"] = ab.cpu()
    res[dev]["p"] = (med["c2"] * (x + med["tau"] * ab.real - med["eta"] * ab.imag)).cpu()
for k in res["cpu"]:
    print(k, (res["cpu"][k] - res["mps"][k]).abs().max().item(), res["cpu"][k].abs().max().item())
