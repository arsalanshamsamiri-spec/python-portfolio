"""
R2 (reach_cost): summary tables + figures from R1 ray-model results.
  - % of brain volume reachable (intrinsic 1.2x26 MPa, nanodroplet 1.2x10.8 MPa) vs element pressure limit
  - axial/coronal/sagittal slices coloured green/amber/red (limit LIMIT MPa), scenario A and B
Run: python R2_reach_figures.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.interpolate import RegularGridInterpolator
from scipy import ndimage

sys.path.insert(0, "/home/user/work/sonic-eeg-code/ablate")
import ablate_common as A

OUT = Path(__file__).resolve().parent; FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
LIMITS = [0.6, 0.8, 1.0, 1.5]
LIMIT = 1.0           # colour line, MPa peak surface pressure per element (see notes: 0.8-1.5 MPa in Michigan arrays)
plt.rcParams.update({"font.size": 13})


def load(tag):
    f = OUT / f"reach_targets_{tag}.csv"
    if not f.exists():
        return None
    return list(csv.DictReader(open(f)))


def num(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else np.inf


summary = []
for tag in ("n594", "n384", "n256"):
    rows = load(tag)
    if rows is None:
        continue
    n = len(rows)
    for sc in ("A", "B"):
        for ps in ("central", "optimistic", "pessimistic"):
            p26 = np.array([num(r, f"{sc}_pel26_{ps}") for r in rows])
            pnd = np.array([num(r, f"{sc}_pelND_{ps}") for r in rows])
            row = dict(array=tag, scenario={"A": "A re-seat helmet per target", "B": "B one seating + stage +-20 mm"}[sc],
                       params=ps, n_targets=n, median_pel26_MPa=round(float(np.median(p26[np.isfinite(p26)])), 3),
                       best_pel26_MPa=round(float(p26.min()), 3))
            for L in LIMITS:
                row[f"pct_intrinsic_le_{L}MPa"] = round(100 * float((p26 <= L).mean()), 1)
                row[f"pct_nanodroplet_le_{L}MPa"] = round(100 * float((pnd <= L).mean()), 1)
            summary.append(row)
A.write_csv(OUT / "reach_summary.csv", summary)
for s in summary:
    if s["params"] == "central":
        print(s["array"], s["scenario"], "best", s["best_pel26_MPa"], "median", s["median_pel26_MPa"],
              {L: (s[f"pct_intrinsic_le_{L}MPa"], s[f"pct_nanodroplet_le_{L}MPa"]) for L in LIMITS})

# ---------------- slices ----------------
rows = load("n594"); meta = json.load(open(OUT / "reach_meta_n594.json"))
lab, aff = A.load_ernie("/home/user/work/sonic-eeg-code/m2m_ernie")
bc = np.array(meta["bc"]); st = meta["step"]
V = np.array([[float(r["vx"]), float(r["vy"]), float(r["vz"])] for r in rows])
o = V.min(0); idx = np.rint((V - o) / st).astype(int); shp = idx.max(0) + 1
axes_ = [o[i] + np.arange(shp[i]) * st for i in range(3)]


def field(key):
    g = np.full(shp, np.nan)
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = [np.log10(num(r, key)) for r in rows]
    # fill outside-brain grid nodes with nearest value so interpolation reaches the brain edge
    m = np.isnan(g)
    if m.any():
        ii = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True)
        g = g[tuple(ii)]
    return RegularGridInterpolator(axes_, g, bounds_error=False, fill_value=None)


def classify(f26, fnd, P):
    p26 = 10 ** f26(P); pnd = 10 ** fnd(P)
    return np.where(p26 <= LIMIT, 2, np.where(pnd <= LIMIT, 1, 0)), p26


brain = np.isin(lab, (1, 2))
cmap = ListedColormap(["#d1453b", "#e8a317", "#2e9d4a"])
tc = A.tumor_center(lab)
for sc, title in (("A", "helmet re-seated for each target"), ("B", "one seating, stage ±20 mm + electronic steering")):
    f26 = field(f"{sc}_pel26_central"); fnd = field(f"{sc}_pelND_central")
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.6))
    for ax, (pl, ai) in zip(axs, (("Axial", 2), ("Coronal", 1), ("Sagittal (25 mm right)", 0))):
        k = int(round(bc[ai] + (25 if ai == 0 else 0)))   # sagittal: 25 mm right of midline (tumour side)
        sl = [slice(None)] * 3; sl[ai] = k
        bm = brain[tuple(sl)]; skull = np.isin(lab[tuple(sl)], (4, 7, 8)); head = lab[tuple(sl)] > 0
        uv = [i for i in range(3) if i != ai]
        U, W = np.meshgrid(np.arange(lab.shape[uv[0]]), np.arange(lab.shape[uv[1]]), indexing="ij")
        P = np.zeros(U.shape + (3,)); P[..., ai] = k; P[..., uv[0]] = U; P[..., uv[1]] = W
        cls, _ = classify(f26, fnd, P.reshape(-1, 3)); cls = cls.reshape(U.shape).astype(float)
        cls[~bm] = np.nan
        ext = [0, lab.shape[uv[0]], 0, lab.shape[uv[1]]]
        bg = np.where(skull, 0.55, np.where(head, 0.15, 0.0))
        ax.imshow(bg.T, origin="lower", cmap="gray_r", vmin=0, vmax=1, extent=ext)
        ax.imshow(cls.T, origin="lower", cmap=cmap, vmin=0, vmax=2, alpha=0.85, extent=ext, interpolation="nearest")
        if abs(tc[ai] - k) < 15:
            ax.add_patch(plt.Circle((tc[uv[0]], tc[uv[1]]), A.TUMOR_D_MM / 2, fill=False, ec="k", lw=2, ls="--"))
        lb = {0: "left → right (mm)", 1: "back → front (mm)", 2: "bottom → top (mm)"}
        ax.set_xlabel(lb[uv[0]]); ax.set_ylabel(lb[uv[1]])
        sel = cls[bm]
        ax.set_title(f"{pl}: green {np.mean(sel==2)*100:.0f}% | amber {np.mean(sel==1)*100:.0f}% | red {np.mean(sel==0)*100:.0f}%", fontsize=13)
        ax.set_xlim(10, lab.shape[uv[0]] - 10); ax.set_ylim(5, lab.shape[uv[1]] - 5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#2e9d4a", label="green: histotripsy alone (1.2×26 MPa)"),
                        Patch(color="#e8a317", label="amber: only with nanodroplets (1.2×10.8 MPa)"),
                        Patch(color="#d1453b", label="red: out of reach")], loc="lower center", ncol=3, fontsize=13, frameon=False)
    fig.suptitle(f"Where the v3.1 helmet can make a lesion in ernie ({title}); element limit {LIMIT} MPa, central skull model",
                 fontsize=15)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIG / f"reach_slices_{sc}.png", dpi=200); plt.close(fig)

# ---------------- % reachable vs element limit ----------------
fig, ax = plt.subplots(figsize=(9, 6))
Ls = np.linspace(0.3, 2.5, 100)
for tag, c in (("n594", "#1f5fa8"), ("n384", "#6a9fd8"), ("n256", "#aac8ec")):
    rr = load(tag)
    if rr is None:
        continue
    p26 = np.array([num(r, "A_pel26_central") for r in rr]); pnd = np.array([num(r, "A_pelND_central") for r in rr])
    ax.plot(Ls, [100 * (p26 <= L).mean() for L in Ls], c=c, lw=2.5, label=f"{tag[1:]} elements, intrinsic 26 MPa")
    ax.plot(Ls, [100 * (pnd <= L).mean() for L in Ls], c=c, lw=2.5, ls="--", label=f"{tag[1:]} elements, nanodroplets")
ax.axvspan(0.8, 1.5, color="0.9", zorder=0); ax.text(0.83, 3, "published element\ncapability 0.8–1.5 MPa", fontsize=11)
ax.set_xlabel("element surface pressure the hardware can make (MPa)"); ax.set_ylabel("% of brain volume reachable")
ax.set_ylim(0, 100); ax.legend(fontsize=10, loc="lower right"); ax.grid(alpha=0.3)
ax.set_title("Stronger elements or nanodroplets buy reach\n(594 el. at 1 MPa: 17% of brain alone, 79% with nanodroplets)", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "reach_vs_element_limit.png", dpi=200); plt.close(fig)
print("figures saved")

# ---------------- element pressure at the A02 tumour site (for R4 time estimates) ----------------
tum = {}
for tag in ("n594", "n384", "n256"):
    rr = load(tag)
    if rr is None:
        continue
    Vt = np.array([[float(r["vx"]), float(r["vy"]), float(r["vz"])] for r in rr])
    d = np.linalg.norm(Vt - tc, axis=1); near = np.argsort(d)[:8]
    w = 1 / (d[near] + 1)
    vals = np.array([num(rr[i], "A_pel26_central") for i in near]); ok = np.isfinite(vals)
    tum[tag] = float(np.exp((np.log(vals[ok]) * w[ok]).sum() / w[ok].sum()))
    tum[tag + "_nd"] = tum[tag] * A.P_NANODROP_MPA / A.P_INTRINSIC_MPA
json.dump(tum, open(OUT / "tumour_pel.json", "w"), indent=1)
print("tumour-site element pressure (central, intrinsic):", tum)
