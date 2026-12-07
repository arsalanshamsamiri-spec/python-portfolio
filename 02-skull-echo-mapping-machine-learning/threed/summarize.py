"""Collect the cached 3D results (reciprocity evaluation from the truth TR recording) and the 2D numbers
-> results/threed_test.csv, threed/summary_table.md, threed/threed_summary.png.  No simulation."""
import importlib.util, json, csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TD = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("r", TD / "run3d.py"); r = importlib.util.module_from_spec(s); s.loader.exec_module(r)
RES = TD.parent / "results"
METHODS = ["naive", "layered_e10", "layered_e05", "layered_true", "ct", "oracle"]
LABEL = {"naive": "naive", "layered_e10": "layered\n+1 mm err", "layered_e05": "layered\n+0.5 mm err",
         "layered_true": "layered\ntrue thick.", "ct": "CT skull\nmodel", "oracle": "full truth\n(TR)"}
GEO = json.loads((TD / "geometry.json").read_text())


def to2d(pos):  # z140_a+00 -> z140_a+000
    z, a = pos.split("_"); return f"{z}_a{int(a[1:]):+04d}"


rows, ph_all = [], {}
for f in sorted(r.CACHE.glob("z*_oracle_A.npy")):
    pos = f.name.split("_oracle")[0]; z, a = int(pos[1:4]), int(pos[6:])
    g = r.get_box(z, a); A = np.load(f); tc = np.load(r.CACHE / f"{pos}_columns.npy")
    ph = {"naive": r.naive_phases()}
    for k in METHODS[1:]:
        fa = r.CACHE / f"{pos}_{k}_A.npy"
        if fa.exists(): ph[k] = -np.angle(np.load(fa))
    ph_all[pos] = ph
    for k in METHODS:
        if k not in ph: continue
        row = dict(slice=pos, method=k, at_target_pct=round(r.recip_pct(A, g[r.TARGET], ph[k]), 2), peak_pct="", shift_mm="",
                   phase_err_vs_oracle_deg=round(r.phase_err_deg(ph[k], ph["oracle"]), 1),
                   bone_mm_mean=round(float(tc[..., 2].mean()), 2), dim="3D", eval="reciprocity")
        fz = r.CACHE / f"{pos}_fire_{k}.npz"
        if fz.exists():
            d = np.load(fz); row.update(peak_pct=round(float(d["peak_pct"]), 2), shift_mm=round(float(d["shift_mm"]), 2))
        rows.append(row)
keys = ["slice", "method", "at_target_pct", "peak_pct", "shift_mm", "phase_err_vs_oracle_deg", "bone_mm_mean", "dim", "eval"]
with open(RES / "threed_test.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)

# 2D: results/baselines.csv (direct fires) + my 2D control (reciprocity, same error definition)
b = pd.read_csv(RES / "baselines.csv") if (RES / "baselines.csv").exists() else pd.DataFrame(columns=["slice", "method", "at_target_pct"])
two = {(x.slice, x.method): x.at_target_pct for x in b.itertuples()}
for fj in (TD / "cache2d").glob("z*_*.json"):
    if fj.stem.startswith("validate"): continue
    p = fj.stem.split("_"); sl, k = "_".join(p[:2]), "_".join(p[2:])
    two.setdefault((sl, k), json.loads(fj.read_text())["at_target_pct"])

tab = {(x["slice"], x["method"]): x["at_target_pct"] for x in rows}
pos = sorted(ph_all)
lines = ["| position | dim | " + " | ".join(METHODS) + " |", "|" + "---|" * (len(METHODS) + 2)]
for p in pos:
    for dim, src, key in (("3D", tab, p), ("2D", two, to2d(p))):
        lines.append(f"| {p} | {dim} | " + " | ".join(f"{src[(key, k)]:.1f}" if (key, k) in src else "-" for k in METHODS) + " |")
(TD / "summary_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
for p in pos:
    print(p, "phase error vs oracle (deg):", {x["method"]: x["phase_err_vs_oracle_deg"] for x in rows if x["slice"] == p})

# ---------------- figure
fig = plt.figure(figsize=(17, 9.5))
ax = fig.add_axes([0.05, 0.12, 0.47, 0.78])
x = np.arange(len(METHODS)); n = len(pos); wd = 0.8 / max(n, 1)
cols = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1"]
for i, p in enumerate(pos):
    xs = x + (i - (n - 1) / 2) * wd
    v3 = [tab.get((p, k), np.nan) for k in METHODS]; v2 = [two.get((to2d(p), k), np.nan) for k in METHODS]
    ax.bar(xs, v3, wd * 0.95, color=cols[i % 4], label=f"3D  {p}")
    ax.plot(xs, v2, "_", color="k", ms=22, mew=3)
    for xx, vv in zip(xs, v3):
        if np.isfinite(vv): ax.text(xx, vv + 0.6, f"{vv:.0f}", ha="center", fontsize=10)
ax.plot([], [], "_", color="k", ms=22, mew=3, label="2D slice, same plane")
ax.set_xticks(x); ax.set_xticklabels([LABEL[k] for k in METHODS], fontsize=12)
ax.set_ylabel("pressure at the 45 mm target (% of water)", fontsize=14)
ax.set_title("3D (27x27 matrix array, 500 kHz) vs the 2D slices", fontsize=15)
ax.legend(fontsize=11, loc="upper left"); ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 55)

# thickness map and phase-error maps for the first position
p = pos[0]; tc = np.load(r.CACHE / f"{p}_columns.npy")
ii = np.searchsorted(r.EIDX, r.EL[:, 1]); jj = np.searchsorted(r.EIDX, r.EL[:, 2])
ext = [-24.3, 24.3, -24.3, 24.3]
PANELS = [[0.58, 0.55, 0.16, 0.34], [0.81, 0.55, 0.16, 0.34], [0.58, 0.08, 0.16, 0.34], [0.81, 0.08, 0.16, 0.34]]
a1 = fig.add_axes(PANELS[0])
im = a1.imshow(tc[..., 3].T, origin="lower", extent=ext, cmap="magma")
a1.axhline(0, color="c", lw=1.5, ls="--"); a1.set_title(f"{p}: bone thickness under each element (mm)\n(dashed = the 2D slice; down = toward the neck)", fontsize=11)
a1.set_xlabel("in-plane (mm)"); a1.set_ylabel("out-of-plane (mm)"); plt.colorbar(im, ax=a1, fraction=0.046)
for j, k in enumerate([k for k in ("naive", "layered_true", "ct") if k in ph_all[p]][:3]):
    d = np.angle(np.exp(1j * (ph_all[p][k] - ph_all[p]["oracle"]))); d -= np.angle(np.exp(1j * d).mean())
    d = np.angle(np.exp(1j * d))
    M = np.full((r.N_EL, r.N_EL), np.nan); M[ii, jj] = np.degrees(d)
    a2 = fig.add_axes(PANELS[j + 1])
    im2 = a2.imshow(M.T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-180, vmax=180)
    a2.axhline(0, color="k", lw=1, ls="--")
    a2.set_title(f"phase error vs truth: {k}\nRMS {r.phase_err_deg(ph_all[p][k], ph_all[p]['oracle']):.0f} deg", fontsize=11)
    a2.set_xlabel("in-plane (mm)"); a2.set_ylabel("out-of-plane (mm)"); plt.colorbar(im2, ax=a2, fraction=0.046, label="deg")
fig.savefig(TD / "threed_summary.png", dpi=120, bbox_inches="tight")
print("saved", TD / "threed_summary.png")
