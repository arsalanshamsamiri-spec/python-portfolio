"""Echo forward model (mirrors common.ping_raw) on the torch solver."""
import sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from solver2 import Solver, DT0
AR = 10; NXC = 160; NY = 256; NT_E = 1712
N_EL = 64; PITCH = 0.75
ELEM_COLS = (NY // 2 + (np.arange(N_EL) - (N_EL - 1) / 2) * PITCH / 0.3).round().astype(int)
PING_COLS = np.arange(ELEM_COLS[0] - 1, ELEM_COLS[-1] + 2)
IDX = ELEM_COLS - PING_COLS[0]


def pulse(kind, t):
    if kind == "pw1200":
        f = 1.2e6; t0 = 1.5 / f; s = 0.6 / f
    else:
        f = 1.0e6; s = 0.35 / f; t0 = 3 * s
    return np.sin(2 * np.pi * f * (t - t0)) * np.exp(-((t - t0) / s) ** 2)


class Echo:
    """sub = time-step multiple of k-Wave's DT (1 = identical steps). Output sampled on t = n*sub*DT0."""
    def __init__(self, nx=NXC, dev="mps", sub=1):
        self.sub = sub
        self.S = Solver(nx, NY, dev, dt=DT0 * sub)
        self.dev = dev
        self.rc = (np.full(len(PING_COLS), AR), PING_COLS)
        self.nt = int(np.ceil(NT_E / sub))

    def sig(self, kind):
        # k-Wave source at step n is the pulse at t=n*DT; with a coarser step the per-step injection is scaled by sub
        t = np.arange(self.nt) * DT0 * self.sub
        return torch.tensor(pulse(kind, t), dtype=torch.float32, device=self.dev)

    def raw(self, c, rho, a, kind="bb0", sig=None, nt=None, **kw):
        sig = self.sig(kind) if sig is None else sig
        if nt: sig = sig[:nt]
        rec = self.S.run(self.S.medium(c, rho, a), self.rc, sig, self.rc, **kw)
        return (rec[:, IDX - 1] + rec[:, IDX] + rec[:, IDX + 1]) / 3
