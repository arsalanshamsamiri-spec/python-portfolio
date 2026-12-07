import sys, numpy as np, torch
sys.path.insert(0, "fwi")
import invert as I
from common import *
ids = sys.argv[1:]
D = torch.tensor(np.stack([I.prep_data(load(i)["echo_bb0"]) for i in ids]), dtype=torch.float32, device=I.DEV)
th0 = torch.tensor(np.stack([I.theta_from_truth(load(i)["g"]) for i in ids]), dtype=torch.float32, device=I.DEV)
e = I.est64(th0)
for i, ee in zip(ids, e):
    t = load(i)["truth"]; print(i, "model-vs-truth MAE: outer %.2f bone %.2f equiv %.2f" % (np.abs(ee[:, 0] + ee[:, 1] - t[:, 0] - t[:, 1]).mean(), np.abs(ee[:, 2] - t[:, 2]).mean(), np.abs(ee[:, 3] - t[:, 3]).mean()))
def env(P):
    X = torch.fft.fft(P, dim=-1); n = P.shape[-1]; h = torch.zeros(n, device=P.device); h[0] = 1; h[1:n // 2] = 2; h[n // 2] = 1
    return torch.abs(torch.fft.ifft(X * h, dim=-1))
def lenv(P, D):
    a, b = env(P) * I.TW, env(D) * I.TW
    return 1 - (a * b).sum((1, 2)) ** 2 / ((a * a).sum((1, 2)) * (b * b).sum((1, 2)))
for what, k in [ ("bone thick", I.NC - 1)]:
    for dz in [-2, -1, -0.5, 0, 0.5, 1, 2]:
        th = th0.clone()
        if k is None: th[:, 0] += dz
        else: th[:, k] += dz
        with torch.no_grad():
            P = I.predict(th)
        print(what, dz, "L2corr", np.round(I.loss_fn(P, D).cpu().numpy(), 3), "env", np.round(lenv(P, D).cpu().numpy(), 3), flush=True)
