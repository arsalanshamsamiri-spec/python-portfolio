import sys; sys.path.insert(0, "skull_model")
from core import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
names = sys.argv[2].split(","); out = sys.argv[1]
fig, ax = plt.subplots(len(names), 3, figsize=(18, 4.2 * len(names)))
for i, n in enumerate(names):
    g = case_grid(n); c1 = v_ct(g)[0]; c2 = VARIANTS["layered_eq_flat"](g)[0]
    for j, (im, t) in enumerate([(c1, "CT c"), (c2, "layered c"), (c2 - c1, "layered - CT")]):
        a = ax[i, j]; h = a.imshow(im[:170], cmap="RdBu_r" if j == 2 else "viridis", vmin=-800 if j == 2 else 1450, vmax=800 if j == 2 else 2800)
        a.plot(m.TARGET[1], m.TARGET[0], "r+"); a.axvline(m.ELEM_COLS[0], c="w", lw=.5); a.axvline(m.ELEM_COLS[-1], c="w", lw=.5)
        for k in range(64): a.plot([m.ELEM_COLS[k], m.TARGET[1]], [AR, m.TARGET[0]], "k-", lw=0.2, alpha=0.3) if k % 8 == 0 else None
        a.set_title(f"{n} {t}"); plt.colorbar(h, ax=a, fraction=0.03)
fig.tight_layout(); fig.savefig(f"skull_model/{out}.png", dpi=55)
