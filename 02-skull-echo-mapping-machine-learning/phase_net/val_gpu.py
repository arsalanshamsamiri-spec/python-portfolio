"""Free validation via reciprocity (fwi/evalgpu): ./run.sh phase_net/val_gpu.py <ck_tag> [<ck_tag> ...]
Prints at_target_pct estimates on the 13 ernie_val slices for naive / each ck (with smoothing + shrink grid)."""
import sys, json
from pathlib import Path
import numpy as np
import torch as _t; _t.set_num_threads(1)
sys.path.insert(0, "fwi")
from common import *
import evalgpu as EG
from phase_net.model import predict_corr, naive_phases

PN = Path(__file__).resolve().parent
VAL = [(f"e{z}_{a}", slice_name(z, a), (z, a)) for z, a in val_ernie()]
H = EG.H_true([(n, zs) for _, n, zs in VAL])
NAIVE = naive_phases()


def smooth_z(z, sig):
    if sig <= 0: return z
    k = np.arange(-int(3 * sig) - 1, int(3 * sig) + 2); w = np.exp(-0.5 * (k / sig) ** 2)
    zr = np.convolve(np.pad(z, len(k) // 2, mode="edge"), w, mode="valid")
    return zr / (np.abs(zr) + 1e-9)


def shrink(z, a):
    zz = a * z + (1 - a) * np.exp(1j * np.angle(z.mean()))
    return zz


def score(ph_list):
    return np.array([EG.at_target_pct(H[k], ph) for k, ph in enumerate(ph_list)])


if __name__ == "__main__":
    nv = score([NAIVE] * len(VAL)); orc = score([-np.angle(h) for h in H])
    print("naive", nv.round(1), nv.mean().round(2), "| oracle", orc.mean().round(2))
    out = {"naive": nv.tolist(), "oracle": orc.tolist(), "names": [v[0] for v in VAL]}
    for tag in sys.argv[1:]:
        zs = []
        for i, _, _ in VAL:
            d = load(i); zs.append(predict_corr({k[5:]: d[k] for k in d if k.startswith("echo_")}, PN / f"ck_{tag}.pt"))
        for sig in (0, 2, 4):
            for a in (1.0, 0.7, 0.5):
                s = score([NAIVE + np.angle(shrink(smooth_z(z / np.abs(z), sig), a)) for z in zs])
                print(f"{tag} sig{sig} a{a}: mean {s.mean():.2f}  (naive {nv.mean():.2f})  beats {int((s > nv).sum())}/13  min diff {np.min(s - nv):.1f}", flush=True)
                out[f"{tag}_s{sig}_a{a}"] = s.tolist()
    json.dump(out, open(PN / f"valgpu_{'_'.join(sys.argv[1:2]) or 'naive'}.json", "w"))
