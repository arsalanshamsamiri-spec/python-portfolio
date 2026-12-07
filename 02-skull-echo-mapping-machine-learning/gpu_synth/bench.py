import sys, time; sys.path.insert(0, "fwi")
from common import *
import torch, fwd, tr
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
d = load("p1")
g = d["g"]
for B in (4, 8):
    ms = [medium(g)] * B
    E = fwd.Echo()
    t0 = time.time()
    with torch.no_grad():
        r = E.raw(*[T([x[j] for x in ms]) for j in range(3)], "bb0")
    torch.mps.synchronize(); print("echo B", B, time.time() - t0, r.shape, torch.mps.driver_allocated_memory() / 1e9, flush=True)
wref = np.load(PCACHE / "water_bb0.npy")
e = r[0].cpu().numpy() - wref
k = d["echo_bb0"]; print("corr", np.corrcoef(e.ravel(), k.ravel())[0, 1])
for B in (4,):
    ms = [medium(extend(g))] * B
    t0 = time.time(); H = tr.transfer(*[T([x[j] for x in ms]) for j in range(3)]); print("tr B", B, time.time() - t0, torch.mps.driver_allocated_memory() / 1e9)
print("phase err", np.degrees(np.abs(np.angle(np.exp(1j * (-np.angle(H[0]) - d["oracle"]))))).mean())
