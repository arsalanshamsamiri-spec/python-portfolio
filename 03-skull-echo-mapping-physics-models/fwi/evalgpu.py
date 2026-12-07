"""Free (GPU) focusing check by reciprocity: efficiency = |sum H_true e^{i phi}| / sum|H_true| (1 = oracle TR)."""
import sys, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
import tr
from model import Curves
DEV = "mps"
T = lambda x: torch.tensor(np.asarray(x, np.float32), device=DEV)


def H_true(names_sl):
    out = []
    todo = [(n, zs) for n, zs in names_sl if not (HERE / f"fwi/cache/H_{n}.npy").exists()]
    for k in range(0, len(todo), 4):
        ch = todo[k:k + 4]; ms = [medium(get_slice(*zs)) for _, zs in ch]
        H = tr.transfer(*[T([x[j] for x in ms]) for j in range(3)])
        for (n, _), h in zip(ch, H): np.save(HERE / f"fwi/cache/H_{n}.npy", h)
    return np.stack([np.load(HERE / f"fwi/cache/H_{n}.npy") for n, _ in names_sl])


def phases_from_theta(theta, M=None):
    M = M or Curves(DEV)
    th = torch.as_tensor(theta, dtype=torch.float32, device=DEV)
    out = []
    for k in range(0, th.shape[0], 4):
        with torch.no_grad():
            c, rho, a = M.medium(th[k:k + 4], nx=NX)
        out.append(-np.angle(tr.transfer(c, rho, a)))
    return np.concatenate(out)


def eff(H, ph):
    return tr.pred_at_target(H, ph)


K_WMGM = 0.10831   # skull_model/core.py: at_target_pct = K |sum H e^{i phi}| for a white/grey-matter target pixel (k-Wave H units)


def at_target_pct(H, ph):
    """GPU 'fire' estimate of common.evaluate()['at_target_pct'] (target pixel in white/grey matter)"""
    return K_WMGM * np.abs((H * np.exp(1j * np.asarray(ph))).sum(-1))
