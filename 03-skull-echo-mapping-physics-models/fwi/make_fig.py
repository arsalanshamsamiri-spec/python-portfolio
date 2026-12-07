"""Summary figure: true vs inverted skull for 3 slices, echo fit, thickness, focusing bars."""
import sys, os, numpy as np, torch, pandas as pd
os.environ.setdefault("NC", "3")
sys.path.insert(0, "fwi")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import invert as I
f = sys.argv[1]; res_csv = sys.argv[2] if len(sys.argv) > 2 else None; out = sys.argv[3] if len(sys.argv) > 3 else "fwi/fwi_summary.png"
d = np.load(f, allow_pickle=True); names = list(d["names"])
show = [int(x) for x in os.environ.get("SHOW", "0,1,2").split(",")]
tt = lambda x: torch.tensor(x, dtype=torch.float32, device="mps")
th = tt(d["theta"][show]); th0 = tt(d["theta0"][show])
with torch.no_grad():
    b = I.M.boundaries(th).cpu().numpy(); b0 = I.M.boundaries(th0).cpu().numpy()
    P = I.predict(th).cpu().numpy()
est = I.est64(th)
COL = {0: (0.05, 0.05, 0.2), 5: (1.0, 0.65, 0.52), 10: (0.85, 0.45, 0.4), 9: (0.7, 0.1, 0.15), 7: (1.0, 0.93, 0.70), 4: (1.0, 0.93, 0.70),
       8: (0.85, 0.75, 0.45), 3: (0.41, 0.64, 1.0), 2: (0.55, 0.55, 0.55), 1: (0.85, 0.85, 0.85), 6: (0.3, 0.8, 0.3)}
rgb = lambda lab: np.stack([sum((lab == k) * c[i] for k, c in COL.items()) for i in range(3)], -1)
fig, ax = plt.subplots(3, len(show), figsize=(5.2 * len(show), 13))
Y = m.Y_MM; tE = np.arange(I.NTC) * I.DTC * 1e6
for j, (s, n) in enumerate(zip(show, names)):
    z, a = int(n[1:4]), int(n[6:]); g = get_slice(z, a)
    A = ax[0, j]; A.imshow(rgb(g[:NXC]), extent=[Y[0], Y[-1], (NXC - AR) * 0.3, -AR * 0.3], aspect="auto")
    for k in range(3):
        A.plot(Y, b[j, k], "c-", lw=2, label="FWI" if k == 0 else None); A.plot(Y, b0[j, k], "w:", lw=1.2, label="start" if k == 0 else None)
    A.set_xlim(-28, 28); A.set_ylim(42, -3); A.set_title(f"{n}: true labels, FWI boundaries", fontsize=11)
    A.set_xlabel("lateral (mm)"); A.set_ylabel("depth below array (mm)"); A.legend(loc="lower right", fontsize=8)
    if "test" in f: D = test_echoes(z, a, "bb0")
    else: D = load(f"e{z}_{a}")["echo_bb0"]
    Dd = I.prep_data(D); e = 32
    A = ax[1, j]; sc = np.abs(Dd).max()
    for q, e in enumerate([12, 32, 52]):
        A.plot(tE, Dd[e] / sc + 2.2 * q, "k-", lw=1.2, label="k-Wave data" if q == 0 else None)
        A.plot(tE, P[j, e] / np.abs(P[j]).max() + 2.2 * q, "r-", lw=1, alpha=.8, label="FWI model" if q == 0 else None)
    A.set_xlabel("time (us)"); A.set_yticks([0, 2.2, 4.4]); A.set_yticklabels(["el 12", "el 32", "el 52"]); A.set_title("echo fit (<0.7 MHz, normalised)", fontsize=11); A.legend(fontsize=8)
    A = ax[2, j]; t = m.true_layers(g)
    A.plot(Y[m.ELEM_COLS], t[:, 3], "k-", lw=2.5, label="true (2800 m/s equivalent)")
    A.plot(Y[m.ELEM_COLS], est[j][:, 3], "r-", lw=2, label="FWI")
    A.plot(Y[m.ELEM_COLS], I.est64(th0)[j][:, 3], "b:", lw=1.5, label="start")
    A.set_xlabel("element position (mm)"); A.set_ylabel("bone thickness (mm)"); A.legend(fontsize=8)
    A.set_title(f"thickness MAE {np.abs(est[j][:, 3] - t[:, 3]).mean():.2f} mm", fontsize=11)
fig.suptitle("SONIC-EEG Day 15: full-waveform inversion of the skull from the array's own echoes", fontsize=14)
fig.tight_layout(); fig.savefig(out, dpi=110); print("saved", out)
