"""GPU time-reversal phases (mirrors skull_echo.tr_phases) and complex transfer H_k (target -> element k)."""
import sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from solver2 import Solver, DT0
from fwd import ELEM_COLS, AR
NX = NY = 256; F0 = 500e3
TARGET = (AR + int(round(45.0 / 0.3)), NY // 2)
NT_F = int(np.ceil(2.0 * (NX * 0.3e-3) / 1500.0 / DT0))
T_F = np.arange(NT_F) * DT0
RAMP = np.clip(T_F / (3 / F0), 0, 1)
_S = {}


def transfer(c, rho, a, dev="mps", seg=64):
    """c, rho, a: (B, 256, 256) torch -> complex H (B, 64) such that TR phases = -angle(H)"""
    if dev not in _S: _S[dev] = Solver(NX, NY, dev, pml=(22, 22))
    S = _S[dev]
    sig = torch.tensor(RAMP * np.sin(2 * np.pi * F0 * T_F), dtype=torch.float32, device=dev)
    with torch.no_grad():
        rec = S.run(S.medium(c, rho, a), ([TARGET[0]], [TARGET[1]]), sig, (np.full(64, AR), ELEM_COLS), seg=seg).cpu().numpy()
    win = T_F > T_F[-1] - 20 / F0
    return (rec[:, :, win] * np.exp(-1j * 2 * np.pi * F0 * T_F[win])[None, None]).sum(-1)


def tr_phases(c, rho, a, dev="mps"):
    return -np.angle(transfer(c, rho, a, dev))


def pred_at_target(H_true, phases):
    """relative focusing efficiency by reciprocity: |sum H e^{i phi}| / sum |H|  (1 = perfect TR)"""
    return np.abs((H_true * np.exp(1j * phases)).sum(-1)) / np.abs(H_true).sum(-1)
