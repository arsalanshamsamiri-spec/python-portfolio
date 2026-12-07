import sys, time, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
from fwdc import EchoC, coarsen
f = int(sys.argv[1]); fc = float(sys.argv[2]); ids = sys.argv[3:]
import os; E = EchoC(f, c_ref=float(os.environ.get("CREF", 2800)))
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
def lp(x, dt):
    n = x.shape[-1]; fr = np.fft.rfftfreq(2 * n, dt)
    X = np.fft.rfft(x, 2 * n, axis=-1) * np.exp(-(fr / fc) ** 4)
    return np.fft.irfft(X, 2 * n, axis=-1)[..., :n]
kind = "bb0"
with torch.no_grad():
    w = m.ASSUMED["water"]; sh = (1, NXC, NY)
    cw = [coarsen(T(np.full(sh, v)), f) for v in w]
    wr = E.raw(*cw, kind).cpu().numpy()[0]
    gs = [load(i)["g"] for i in ids]; ms = [medium(g) for g in gs]
    cs = [coarsen(T([x[k] for x in ms]), f) for k in range(3)]
    t0 = time.time(); R = E.raw(*cs, kind).cpu().numpy(); print("sim", time.time() - t0)
for i, r in zip(ids, R):
    r = lp(r - wr, DT * f)
    ref = lp(load(i)[f"echo_{kind}"], DT)[:, ::f][:, :r.shape[1]]
    a = (r * ref).sum() / (r * r).sum()
    # best lag
    xc = [np.sum(np.roll(r, s, 1) * ref) for s in range(-5, 6)]
    print(i, "rel err %.3f corr %.4f gain %.3f bestlag %d" % (np.linalg.norm(r - ref) / np.linalg.norm(ref), (r * ref).sum() / np.linalg.norm(r) / np.linalg.norm(ref), a, np.argmax(xc) - 5), flush=True)
def shift(x, tau, dt):
    n = x.shape[-1]; fr = np.fft.rfftfreq(2 * n, dt)
    return np.fft.irfft(np.fft.rfft(x, 2 * n, axis=-1) * np.exp(-2j * np.pi * fr * tau), 2 * n, axis=-1)[..., :n]
taus = np.arange(-200, 201, 10) * 1e-9
tot = np.zeros(len(taus))
for i, r in zip(ids, R):
    r = lp(r - wr, DT * f); ref = lp(load(i)[f"echo_{kind}"], DT)[:, ::f][:, :r.shape[1]]
    errs = [np.linalg.norm(shift(r, t, DT * f) - ref) / np.linalg.norm(ref) for t in taus]
    tot += errs; j = np.argmin(errs); print(i, "best tau ns", taus[j] * 1e9, "err %.3f" % errs[j])
print("common best tau", taus[np.argmin(tot)] * 1e9)
