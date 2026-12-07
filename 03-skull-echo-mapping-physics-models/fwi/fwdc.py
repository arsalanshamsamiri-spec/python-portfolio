"""Coarse echo forward model: grid step 0.3*f mm, time step DT0*f; for low-passed (<~1 MHz) data."""
import sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from solver2 import Solver, DT0, DX
from fwd import pulse, ELEM_COLS, PING_COLS, AR, NXC, NY, NT_E


class EchoC:
    def __init__(self, f=2, dev="mps", nx=NXC, pml=(10, 16), tmax=55e-6, c_ref=2800.0):
        self.f, self.dev = f, dev
        self.nx, self.ny = nx // f, NY // f
        self.S = Solver(self.nx, self.ny, dev, dt=DT0 * f, dx=DX * f, pml=pml, c_ref=c_ref)
        self.nt = int(np.ceil(tmax / (DT0 * f)))
        self.t = np.arange(self.nt) * DT0 * f
        self.ar = AR // f
        cols = np.arange(PING_COLS[0], PING_COLS[-1] + 1)
        self.src_cols = np.unique(np.round(cols / f).astype(int))
        self.rec_cols = np.arange(self.ny)
        # receiver weights: element = mean of fine cols c-1,c,c+1, linearly interpolated from coarse cols
        Wm = np.zeros((len(ELEM_COLS), self.ny))
        for i, c in enumerate(ELEM_COLS):
            for cc in (c - 1, c, c + 1):
                x = cc / f; k = int(np.floor(x)); w = x - k
                Wm[i, k] += (1 - w) / 3; Wm[i, k + 1] += w / 3
        self.Wm = torch.tensor(Wm, dtype=torch.float32, device=dev)

    def sig(self, kind):
        return torch.tensor(pulse(kind, self.t), dtype=torch.float32, device=self.dev)

    def raw(self, c, rho, a, kind="bb0", sig=None, nt=None, **kw):
        """c, rho, a on the COARSE grid (B, nx, ny)"""
        sig = self.sig(kind) if sig is None else sig
        if nt: sig = sig[:nt]
        rc = (np.full(len(self.src_cols), self.ar), self.src_cols)
        rec = self.S.run(self.S.medium(c, rho, a), rc, sig, (np.full(self.ny, self.ar), self.rec_cols), **kw)
        return torch.einsum("ey,byt->bet", self.Wm, rec)


def coarsen(x, f):
    """centred low-pass + decimation of a (B, nx, ny) fine field: coarse point k sits on fine point f*k"""
    k1 = torch.tensor(np.convolve(np.ones(f), np.ones(f)) / f ** 2, dtype=x.dtype, device=x.device)   # triangle, length 2f-1
    K = (k1[:, None] * k1[None, :])[None, None]
    xp = torch.nn.functional.pad(x[:, None], (f - 1, f - 1, f - 1, f - 1), mode="replicate")
    return torch.nn.functional.conv2d(xp, K, stride=f)[:, 0]
