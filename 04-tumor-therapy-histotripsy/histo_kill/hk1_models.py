"""Step 1 figure: cavitation probability per pulse, cell kill vs cavitation events, bubble-cloud memory."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hk_common as H

fig, axs = plt.subplots(1, 3, figsize=(19, 5.8))
p = np.linspace(0, 40, 400)
ax = axs[0]
ax.plot(p, H.p_cav(p, "intrinsic"), c="#c0392b", lw=3, label="intrinsic: 26 MPa, σ 2.0")
ax.plot(p, H.p_cav(p, "nanodroplet"), c="#2471a3", lw=3, label="nanodroplet: 10.8 MPa, σ 1.6")
# literature points: Theranostics 2013 Pcav=0.15 at 9.01, 0.5 at 10.77, 1 at >=15.9 MPa; Vlaisavljevich 2015 liver 500 kHz 25.3 (sigma 2.0)
ax.plot([9.01, 10.77, 15.9], [0.15, 0.5, 1.0], "o", c="#2471a3", ms=10, mfc="white", mew=2, label="Vlaisavljevich 2013 (droplets)")
ax.plot([25.3 - 2.0, 25.3, 25.3 + 2.0], [0.15, 0.5, 0.85], "s", c="#c0392b", ms=10, mfc="white", mew=2, label="Vlaisavljevich 2015 (liver, ±σ)")
ax.set_xlabel("peak negative pressure at the spot (MPa)", fontsize=14); ax.set_ylabel("chance a pulse makes a bubble cloud", fontsize=14)
ax.set_title("1. Bubbles need a pressure threshold", fontsize=15); ax.legend(fontsize=11, loc="center right")
ax = axs[1]
n = np.logspace(0, 3.5, 300)
for n0, ls in ((10, ":"), (30, "-"), (100, "--")):
    ax.plot(n, 100 * (1 - np.exp(-n / n0)), ls, c="#c0392b", lw=2.5, label=f"intrinsic, n0 = {n0}" + (" (baseline)" if n0 == 30 else ""))
for n0, ls in ((300, "-"),):
    ax.plot(n, 100 * (1 - np.exp(-n / n0)), ls, c="#2471a3", lw=2.5, label=f"nanodroplet, n0 = {n0} (baseline)")
ax.axhline(99, c="k", ls=":", lw=1.5); ax.text(1.2, 101.5, "goal: 99 % of cells killed", fontsize=12); ax.set_ylim(-3, 125)
ax.plot([900], [95], "D", c="#2471a3", ms=10, mfc="white", mew=2, label="droplets: >95 % after 1500 pulses at 10 Hz (≈900 useful)")
ax.set_xscale("log"); ax.set_xlabel("bubble clouds that hit one spot of tissue", fontsize=14); ax.set_ylabel("cells destroyed (%)", fontsize=14)
ax.set_title("2. Kill needs many clouds per spot", fontsize=15); ax.set_xlim(1, 3e4); ax.legend(fontsize=9.5, loc="lower right", framealpha=0.95)
ax = axs[2]
dt = np.logspace(np.log10(1e-3), np.log10(0.5), 300)
ax.plot(dt * 1000, H.mem_eff(dt), c="#7d3c98", lw=3, label="model used here")
ax.plot([2, 50, 200], [0.085, 0.20, 1.0], "o", c="#7d3c98", ms=10, mfc="white", mew=2, label="Wang et al. 2012 (RBC phantom)")
ax.set_xscale("log"); ax.set_xlabel("time since this spot was last hit (ms)", fontsize=14); ax.set_ylabel("useful kill per pulse (fraction)", fontsize=14)
ax.axvspan(200, 500, color="#7d3c98", alpha=0.08); ax.text(210, 0.45, "interleave so each\nspot waits ≥ 200 ms", fontsize=12)
ax.set_title("3. Bubble memory: don't hit the same spot too fast", fontsize=15); ax.legend(fontsize=11, loc="upper left")
for a in axs: a.tick_params(labelsize=12); a.grid(alpha=0.3, which="both")
fig.suptitle("The three rules of histotripsy dose (all from published experiments)", fontsize=16)
fig.tight_layout(); fig.savefig(H.FIG / "dose_models.png", dpi=200)
rows = [dict(p_MPa=round(x, 2), pcav_intrinsic=round(float(H.p_cav(x, "intrinsic")), 4), pcav_nanodroplet=round(float(H.p_cav(x, "nanodroplet")), 4)) for x in p[::4]]
H.A.write_csv(H.OUT / "dose_models_pcav.csv", rows)
H.A.write_csv(H.OUT / "dose_models_memory.csv", [dict(dt_ms=round(d * 1000, 2), efficiency=round(float(H.mem_eff(d)), 4)) for d in dt[::10]])
