"""Peak-temperature slice maps for chosen plans (re-runs them with full fields).
python maps.py  -> figures/peak_temperature_maps.png, results/peak_maps.npz"""
import sys, os, csv
sys.argv = ["plans.py", "hist", "2"]
import numpy as np
import plans as P
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S, m = P.S, P.m
rows = list(csv.DictReader(open("results/histotripsy_plans_s2.csv")))


def pick(plan, Np, mode="inter", lim="therapy_skull47"):
    for r in rows:
        if r["plan"] == plan and int(r["pulses_per_spot"]) == Np and r["ordering"] == mode and not r["pause"] \
                and r["limit"] == lim and r["T"] == "0.4" and r["feasible"] == "True":
            return float(r["total_pulse_rate_Hz"])


runs = []
for plan, Np, thr in (("intrinsic", 50, P.A.P_INTRINSIC_MPA), ("nanodroplet", 50, P.A.P_NANODROP_MPA)):
    R = pick(plan, Np)
    if R:
        s = P.hist_schedule(R, Np, "inter", 0.40, thr)
        o = S.run(s + [(P.TAIL_S, None)], full=True)
        runs.append((f"{'26 MPa' if plan=='intrinsic' else 'Nanodroplet'} histotripsy, {Np} pulses/spot\n"
                     f"{P.sched_time(s)/60:.1f} min at {R:.0f} pulses/s", o))
# HIFU: highest CW drive with skull <= 47 C (from the cache), run for 20 min
import pickle
cf = pickle.load(open("cache_hifu_s2.pkl", "rb"))
ok = [k for k, v in cf.items() if k[1] == "hifu" and k[3] == 0.4 and k[4] == "edge" and k[5] is None and not k[6] and v["skull_peak"] <= 47]
if ok:
    k = max(ok, key=lambda k: k[2])
    q = P.hifu_q(k[2], 0.4, "edge")[0]
    o = S.run([(1200.0, q), (P.TAIL_S, None)], full=True)
    runs.append((f"Thermal HIFU, {594*(k[2]*1e6)**2*np.pi*0.005**2/3e6:.0f} W CW, 20 min\n(highest power with skull <= 47 C)", o))

tc = np.round(m.tc / m.s).astype(int)
lab = m.lab
fig, axs = plt.subplots(2, len(runs), figsize=(5.2 * len(runs), 9.5), squeeze=False)
save = {}
for j, (ttl, o) in enumerate(runs):
    G = S.to_grid(o["Tmax"] - S.T0, fill=np.nan)
    save[f"rise_{j}"] = G.astype(np.float32)
    vmax = max(2.0, np.nanpercentile(G[m.tissue & ~m.ptv], 99.99))
    for i, (sl, name, xl) in enumerate(((np.s_[:, :, tc[2]], "axial (top view)", "left-right (mm)"),
                                        (np.s_[:, tc[1], :], "coronal (front view)", "left-right (mm)"))):
        ax = axs[i, j]
        img = G[sl].T
        ext = [0, img.shape[1] * m.s, 0, img.shape[0] * m.s]
        im = ax.imshow(img, origin="lower", cmap="inferno", vmin=0, vmax=vmax, extent=ext)
        ax.contour(np.isin(lab[sl], (7, 8)).T.astype(float), [0.5], colors="cyan", linewidths=0.8, extent=ext)
        ax.contour(m.ptv[sl].T.astype(float), [0.5], colors="lime", linewidths=1.2, extent=ext)
        ax.contour(m.water[sl].T.astype(float), [0.5], colors="#86b6ef", linewidths=0.6, linestyles="dotted", extent=ext)
        ax.set_title((ttl + "\n" if i == 0 else "") + name, fontsize=11)
        ax.set_xlabel(xl); ax.set_ylabel("back-front (mm)" if i == 0 else "bottom-top (mm)"); ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.046, label="peak rise above start (C)")
fig.suptitle("Where the heat goes: peak temperature rise (cyan = skull, green = tumour + margin, dotted = water)", fontsize=13)
fig.tight_layout(); fig.savefig("figures/peak_temperature_maps.png", dpi=200); plt.close(fig)
np.savez_compressed("results/peak_maps.npz", **save, labels=lab.astype(np.uint8), ptv=m.ptv)
print("maps done", [r[0].replace("\n", " ") for r in runs])
