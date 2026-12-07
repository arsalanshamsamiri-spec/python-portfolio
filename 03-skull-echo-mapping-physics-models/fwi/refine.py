"""Stage 3: after the envelope+L2 stages, scan a global bone-thickness offset (forward only, L2corr loss),
then (optionally) scan per-third offsets, then a few more L2 iterations.  Usage: refine.py <kind> <in_tag> <out_tag>"""
import sys, os, time, numpy as np, torch
os.environ.setdefault("NC", "3")
sys.path.insert(0, "fwi")
import invert as I
from common import *
kind, tin, tout = sys.argv[1], sys.argv[2], sys.argv[3]
ITER2 = int(os.environ.get("ITER2", 15))
st = np.load(f"fwi/inv_{kind}{tin}.npz", allow_pickle=True); names = list(st["names"])
zs = [(int(n[1:4]), int(n[6:])) for n in names]
if kind == "test": D = [test_echoes(z, a, "bb0") for z, a in zs]
else: D = [load(f"e{z}_{a}")["echo_bb0"] for z, a in zs]
Dt = torch.tensor(np.stack([I.prep_data(d) for d in D]), dtype=torch.float32, device=I.DEV)
th = torch.tensor(st["theta"], dtype=torch.float32, device=I.DEV)
B = th.shape[0]
def scan(th, offs, region=None):
    L = []
    for o in offs:
        t2 = th.clone()
        if region is None: t2[:, 2] = (t2[:, 2] + o).clamp(min=0.3)
        else: t2[:, 2, region] = (t2[:, 2, region] + o).clamp(min=0.3)
        with torch.no_grad(): L.append(I.loss_fn(I.predict(t2), Dt).cpu().numpy())
    L = np.array(L); j = L.argmin(0)
    print("scan", region, "best offs", [offs[k] for k in j], "loss", np.round(L.min(0), 3), flush=True)
    t2 = th.clone()
    for b in range(B):
        if region is None: t2[b, 2] = (t2[b, 2] + offs[j[b]]).clamp(min=0.3)
        else: t2[b, 2, region] = (t2[b, 2, region] + offs[j[b]]).clamp(min=0.3)
    return t2, L
offs = list(np.arange(-3, 5.01, 0.5))
th, L0 = scan(th, offs)
for reg in [slice(0, 4), slice(4, 8), slice(8, 12)]:
    th, _ = scan(th, [-1.0, -0.5, 0.0, 0.5, 1.0], reg)
theta = th.clone().requires_grad_(True)
opt = torch.optim.Adam([theta], lr=0.08); hist = []
for it in range(ITER2):
    t0 = time.time(); opt.zero_grad()
    l = I.loss_fn(I.predict(theta), Dt); l.sum().backward(); opt.step()
    with torch.no_grad(): theta[:, 1:] = theta[:, 1:].clamp(0.2, 20)
    hist.append(l.detach().cpu().numpy()); print(it, "loss", np.round(hist[-1], 3), "%.0f s" % (time.time() - t0), flush=True)
theta = theta.detach()
np.savez(f"fwi/inv_{kind}{tout}.npz", theta=theta.cpu().numpy(), theta0=st["theta0"], theta_stage2=st["theta"], names=names,
         hist=np.array(hist), est=I.est64(theta), est0=st["est0"])
print("saved", flush=True)
