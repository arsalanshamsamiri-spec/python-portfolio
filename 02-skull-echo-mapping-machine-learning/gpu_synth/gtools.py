"""GPU tools with coarser time steps (sub-stepping) for fast synthetic data. Mirrors fwi/tr.py and fwi/fwd.py."""
import sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "fwi"))
from solver2 import Solver, DT0
import fwd
from fwd import ELEM_COLS, AR, PING_COLS, IDX
NX = NY = 256; F0 = 500e3
TARGET = (AR + int(round(45.0 / 0.3)), NY // 2)
DEV = "mps"
_S = {}


def transfer(c, rho, a, sub=1, seg=64):
    """(B,256,256) torch -> complex H (B,64); TR phases = -angle(H)"""
    key = ("tr", sub)
    if key not in _S: _S[key] = Solver(NX, NY, DEV, dt=DT0 * sub, pml=(22, 22))
    S = _S[key]; dt = DT0 * sub
    nt = int(np.ceil(2.0 * (NX * 0.3e-3) / 1500.0 / dt)); t = np.arange(nt) * dt
    ramp = np.clip(t / (3 / F0), 0, 1)
    sig = torch.tensor(ramp * np.sin(2 * np.pi * F0 * t), dtype=torch.float32, device=DEV)
    with torch.no_grad():
        rec = S.run(S.medium(c, rho, a), ([TARGET[0]], [TARGET[1]]), sig, (np.full(64, AR), ELEM_COLS), seg=seg, ckpt=False).cpu().numpy()
    win = t > t[-1] - 20 / F0
    return (rec[:, :, win] * np.exp(-1j * 2 * np.pi * F0 * t[win])[None, None]).sum(-1)


class Echo(fwd.Echo):
    def raw_nograd(self, c, rho, a, kind):
        with torch.no_grad():
            return self.raw(c, rho, a, kind, ckpt=False)
