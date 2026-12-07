import sys, time; sys.path.insert(0, "gpu_synth")
from common import *
import torch, gtools as G
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
ids = ["p1", "p1001", "e136_85", "e148_100"]
ds = [load(i) for i in ids]
gs = [extend(d["g"]) if i[0] == "p" else get_slice(*map(int, i[1:].split("_"))) for i, d in zip(ids, ds)]
ms = [medium(g) for g in gs]
for sub in (3, 2):
    t0 = time.time(); H = G.transfer(*[T([x[j] for x in ms]) for j in range(3)], sub=sub); dtm = time.time() - t0
    err = [np.degrees(np.abs(np.angle(np.exp(1j * (-np.angle(h) - d["oracle"]))))).mean() for h, d in zip(H, ds)]
    eff = [np.abs((h * np.exp(1j * d["oracle"])).sum()) / np.abs(h).sum() for h, d in zip(H, ds)]
    print("TR sub", sub, f"{dtm:.0f}s", np.round(err, 2), np.round(eff, 4), flush=True)
for sub in (2,):
    E = G.Echo(sub=sub)
    for kind in ("bb0", "pw1200"):
        wm = medium(np.zeros((160, 256), np.uint8))
        t0 = time.time()
        r = E.raw_nograd(*[T([x[j][:160] for x in ms + [wm]]) for j in range(3)], kind).cpu().numpy(); dtm = time.time() - t0
        e = r[:4] - r[4:5]
        cs = [np.corrcoef(e[k].ravel(), ds[k][f"echo_{kind}"][:, ::sub][:, :e.shape[-1]].ravel())[0, 1] for k in range(4)]
        gn = [np.std(e[k]) / np.std(ds[k][f"echo_{kind}"][:, ::sub]) for k in range(4)]
        print("echo sub", sub, kind, f"{dtm:.0f}s", e.shape, np.round(cs, 4), np.round(gn, 3), flush=True)
