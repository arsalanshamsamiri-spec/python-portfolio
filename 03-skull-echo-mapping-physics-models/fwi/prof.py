import sys, time, torch, numpy as np
sys.path.insert(0, "fwi")
from solver import Solver
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
S = Solver(160, 256)
c = torch.full((B, 160, 256), 1500., device="mps"); med = S.medium(c, c * 0 + 1000, c * 0 + 0.0022)
p = torch.randn(B, S.NX, S.NY, device="mps")
F, iF = torch.fft.rfft2, lambda X: torch.fft.irfft2(X, s=(S.NX, S.NY))
def tm(name, fn, n=50):
    fn(); torch.mps.synchronize(); t = time.time()
    for _ in range(n): y = fn()
    torch.mps.synchronize(); print(name, (time.time() - t) / n * 1e3, "ms")
tm("rfft2", lambda: F(p))
P = F(p)
tm("cmul", lambda: S.dxp * P)
tm("irfft2", lambda: iF(P))
tm("deriv", lambda: iF(S.dxp * P))
tm("real mul", lambda: med["irx"] * p)
ri = torch.arange(66, device="mps") + 5000
tm("gather", lambda: p.reshape(B, -1)[:, ri])
with torch.no_grad():
    sig = torch.randn(64, device="mps")
    st = (p * 0,) * 5
    tm("64 steps", lambda: S._steps(st, med, sig, p[:1] * 0, ri, 1.0), n=3)
