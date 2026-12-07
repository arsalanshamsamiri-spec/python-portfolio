import sys, time, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
from fwd import Echo
sub = int(sys.argv[1]); ids = sys.argv[2:]
E = Echo(sub=sub)
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
w = m.ASSUMED["water"]
tk = np.arange(NT_E) * DT
for kind in ["bb0", "pw1200"]:
    with torch.no_grad():
        sh = (1, NXC, NY)
        t0 = time.time()
        wr = E.raw(T(np.full(sh, w[0])), T(np.full(sh, w[1])), T(np.full(sh, w[2])), kind).cpu().numpy()[0]
        torch.mps.synchronize(); print("water sim s", round(time.time() - t0, 1), flush=True)
        ts = np.arange(E.nt) * DT * sub
        up = lambda r: np.stack([np.interp(tk, ts, x) for x in r])
        wr = up(wr)
        kw_w = np.load(PCACHE / f"water_{kind}.npy")
        print(kind, "water raw rel err %.3f amp ratio %.3f" % (np.linalg.norm(wr - kw_w) / np.linalg.norm(kw_w), np.abs(wr).max() / np.abs(kw_w).max()))
        gs = [load(i)["g"] for i in ids]
        cs = [medium(g) for g in gs]
        t0 = time.time()
        R = E.raw(T([c[0] for c in cs]), T([c[1] for c in cs]), T([c[2] for c in cs]), kind).cpu().numpy()
        print("batch sim s", round(time.time() - t0, 1))
        for i, r in zip(ids, R):
            r = up(r) - wr; ref = load(i)[f"echo_{kind}"]
            a = (r * ref).sum() / (r * r).sum()
            print(kind, i, "echo rel err %.3f corr %.4f best gain %.3f" % (np.linalg.norm(r - ref) / np.linalg.norm(ref),
                  (r * ref).sum() / np.linalg.norm(r) / np.linalg.norm(ref), a), flush=True)
