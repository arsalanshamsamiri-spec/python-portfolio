"""Step 0: v3.1 helmet focal field on a 0.5 mm grid (field matrix for Monte Carlo), focal gain, steering loss."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import time, numpy as np
import hk_common as H

t0 = time.time()
h = 0.5
xs = np.arange(-5, 5 + h / 2, h); zs = np.arange(-10, 10 + h / 2, h)
X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
obs = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
Hm = H.field_matrix(obs, sub=2)
w0 = np.ones(Hm.shape[1], np.complex64)
f0 = Hm @ w0
G = np.abs(f0).max()
a = (np.abs(f0) / G).reshape(X.shape)
c = len(xs) // 2; cz = len(zs) // 2
def fwhm(v, ax):
    m = v >= 0.5; return np.ptp(ax[m]) + h
print(f"focal gain G = {G:.1f} (unit element surface pressure); FWHM lat {fwhm(a[:, c, cz], xs):.1f} mm, ax {fwhm(a[c, c, :], zs):.1f} mm  [{time.time()-t0:.0f}s]")

# steering loss: peak pressure at the steered target / centre peak
pos = H.layout()
rows = []
for d in (0, 2.5, 5, 7.5, 10, 15, 20):
    for name, t in (("lateral", (d, 0, 0)), ("axial", (0, 0, d)), ("axial-", (0, 0, -d))):
        t = np.array(t, float)
        w = np.exp(1j * H.K * (np.linalg.norm(pos - t, axis=1) - np.linalg.norm(pos, axis=1)))
        Ht = H.field_matrix(t[None], sub=2)
        g = abs((Ht @ w)[0]) / G
        rows.append(dict(offset_mm=d, direction=name, rel_gain=round(float(g), 4)))
        print(name, d, round(float(g), 3))
H.A.write_csv(H.OUT / "steering_loss.csv", rows)
np.savez_compressed(H.OUT / "field_matrix.npz", H=Hm, xs=xs, zs=zs, G=G)
print(f"done {time.time()-t0:.0f}s")
