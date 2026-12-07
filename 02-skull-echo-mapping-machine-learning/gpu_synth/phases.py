"""Predicted skull parameters -> skull_model.build_medium -> GPU TR phases (cached), plus scoring by reciprocity."""
import sys, hashlib
sys.path.insert(0, "gpu_synth"); sys.path.insert(0, "skull_model")
from common import *
import torch
torch.set_num_threads(1)
import gtools as G
import importlib.util as _ilu
_sp = _ilu.spec_from_file_location('skull_model_model', str(HERE / 'skull_model/model.py')); _smm = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_smm)
build_medium = _smm.build_medium

GS = HERE / "gpu_synth"; TRC = GS / "trcache"; TRC.mkdir(exist_ok=True)
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
K_WMGM = 0.10831
NAIVE = m.naive_phases()


def model_phases(P_list, keys=("d_water", "d_soft", "d_peq")):
    """P_list: list of (5,64) param arrays (d_water, d_soft, d_peq, ...) -> list of 64 TR phases (GPU, cached by content)"""
    out = [None] * len(P_list); todo = []
    for i, P in enumerate(P_list):
        h = hashlib.md5(np.round(np.asarray(P[:3], np.float32), 3).tobytes()).hexdigest()[:16]
        f = TRC / f"{h}.npy"
        if f.exists(): out[i] = np.load(f)
        else: todo.append((i, f, P))
    for k in range(0, len(todo), 4):
        ch = todo[k:k + 4]
        ms = [build_medium(dict(zip(keys, P[:3]))) for _, _, P in ch]
        H = G.transfer(*[T([x[j] for x in ms]) for j in range(3)])
        for (i, f, _), h in zip(ch, H):
            ph = -np.angle(h); np.save(f, ph); out[i] = ph
    return out


def H_val(i):
    z, a = map(int, i[1:].split("_")); return np.load(HERE / f"fwi/cache/H_{slice_name(z, a)}.npy")


def H_test(z, a):
    return np.load(HERE / f"skull_model/cache/tr_{slice_name(z, a)}__oracle.npy")


def pct(H, ph):
    return K_WMGM * np.abs((H * np.exp(1j * np.asarray(ph))).sum(-1))


def blend(ph, lam, ref=NAIVE):
    """shrink towards naive along the circle: ref + lam * wrap(ph - ref)"""
    return ref + lam * np.angle(np.exp(1j * (np.asarray(ph) - ref)))
