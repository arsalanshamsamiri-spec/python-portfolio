"""k-Wave evaluation of inverted skulls: TR phases through the inverted model (common.tr_phases_medium, 1 sim)
then common.evaluate on the TRUE slice (1 sim).  Usage: ./run.sh fwi/kwave_eval.py <inv.npz> <method> <part> <nparts> [val]"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
from model import Curves
f, method, part, npart = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = np.load(f, allow_pickle=True); names = list(d["names"])
M = Curves("cpu", int(os.environ.get("NC", 3)))
out = HERE / f"fwi/kw_{method}"; out.mkdir(exist_ok=True)
for i, n in enumerate(names):
    if i % npart != part: continue
    p = out / f"{n}.json"
    if p.exists(): continue
    z, a = int(n[1:4]), int(n[6:])
    with torch.no_grad():
        c, rho, al = [x[0].numpy().astype(float) for x in M.medium(torch.tensor(d["theta"][i:i + 1], dtype=torch.float32), nx=NX)]
    ph = tr_phases_medium(c, rho, al)
    st = evaluate(get_slice(z, a), ph)
    st["phases"] = list(map(float, ph)); json.dump(st, open(p, "w"))
    print(n, st["at_target_pct"], flush=True)
