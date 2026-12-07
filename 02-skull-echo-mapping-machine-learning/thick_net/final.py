"""Collect thick_net outputs: results csv, test_phases.npz, test_estimates.npz, summary PNG.
../.venv/bin/python thick_net/final.py <method> [<method2> ...]   (run via ./run.sh)"""
import sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common, prep
from model import predict, load_ensemble

methods = sys.argv[1:] or ["thicknet"]
base = {}
bf = common.RESULTS / "baselines.csv"
if bf.exists():
    for r in csv.DictReader(open(bf)): base[(r["slice"], r["method"])] = float(r["at_target_pct"])

# ---- focusing rows / phases
phases, ests, rows = {}, {}, []
for meth in methods:
    f = HERE / f"focus_test_{meth}.jsonl"
    if not f.exists(): continue
    recs = {}
    for l in open(f):
        r = json.loads(l); recs[r["slice"]] = r
    for z, a in common.TEST:
        n = common.slice_name(z, a)
        if n not in recs: continue
        r = recs[n]
        phases[f"{meth}__{n}"] = np.array(r["phases"])
        rows.append({k: r[k] for k in ["slice", "method", "at_target_pct", "peak_pct", "shift_mm", "thickness_mae_mm", "d0_mae_mm"]})
    fv = HERE / f"focus_val_{meth}.jsonl"
    if fv.exists():
        for l in open(fv):
            r = json.loads(l); phases[f"{meth}__val__{r['slice']}"] = np.array(r["phases"])
if rows:
    out = common.RESULTS / "thick_net_test.csv"
    if out.exists(): out.unlink()
    common.write_rows("thick_net_test", rows)
np.savez(HERE / "test_phases.npz", **phases)

# ---- estimates for every test slice (64 x K) + truth, and validation estimates
nets = load_ensemble()
for z, a in common.TEST:
    n = common.slice_name(z, a)
    try:
        ech = {k: common.test_echoes(z, a, k) for k in prep.PINGS}
    except Exception as ex:
        print("no echoes", n, ex); continue
    ests[f"test__{n}"] = predict(ech, nets); ests[f"truth__{n}"] = prep.rich_layers(common.get_slice(z, a))
for i in json.load(open(HERE / "val_ernie.json")):
    try: d = common.load(i)
    except Exception: continue
    ests[f"val__{i}"] = predict({k: d[f"echo_{k}"] for k in prep.PINGS}, nets); ests[f"truth__{i}"] = prep.rich_layers(d["g"])
ests["targets"] = np.array(prep.TARGETS)
np.savez(HERE / "test_estimates.npz", **ests)

# ---- figure: true vs estimated thickness for the 12 test slices
tn = [common.slice_name(z, a) for z, a in common.TEST if f"test__{common.slice_name(z, a)}" in ests]
if tn:
    fig, ax = plt.subplots(3, 4, figsize=(18, 11), sharex=True); y = common.m.Y_MM[common.m.ELEM_COLS]
    for a_, n in zip(ax.flat, tn):
        t = ests[f"truth__{n}"]; e = ests[f"test__{n}"]
        a_.plot(y, t[:, 2], "k-", lw=2.5, label="true bone (travel-time equiv.)")
        a_.plot(y, e[:, 2], "o-", ms=3, color="#d0632b", label="CNN estimate")
        a_.plot(y, t[:, 0] + t[:, 1], "-", color="#3a7bd5", lw=1.5, label="true skin+water depth")
        a_.plot(y, e[:, 0] + e[:, 1], "--", color="#3a7bd5", lw=1.2, label="estimated depth")
        mae = np.abs(e[:, 2] - t[:, 2]).mean()
        foc = [r for r in rows if r["slice"] == n and r["method"] == methods[0]]
        ft = f" | focus {foc[0]['at_target_pct']:.1f}% (naive {base.get((n, 'naive'), float('nan')):.1f}%)" if foc else ""
        a_.set_title(f"{n}: bone MAE {mae:.2f} mm{ft}", fontsize=10)
        a_.set_ylabel("mm"); a_.grid(alpha=.3)
    for a_ in ax[-1]: a_.set_xlabel("element position (mm)")
    ax[0, 0].legend(fontsize=8)
    allm = np.mean([np.abs(ests[f"test__{n}"][:, 2] - ests[f"truth__{n}"][:, 2]).mean() for n in tn])
    fig.suptitle(f"thick_net CNN (both pings, ensemble): bone thickness on the 12 held-out occipital ernie slices, mean MAE {allm:.2f} mm", fontsize=13)
    fig.tight_layout(); fig.savefig(HERE / "thick_net_summary.png", dpi=110); plt.close(fig)
    print("mean test thickness MAE", allm)
for r in rows: print(r)
