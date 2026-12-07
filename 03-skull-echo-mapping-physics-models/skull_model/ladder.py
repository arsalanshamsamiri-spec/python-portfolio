"""ladder table + figure. value per case/variant = reciprocity score of the TR sim if cached, else the ray screen.
./run.sh skull_model/ladder.py <caseset> <tag>"""
import sys; sys.path.insert(0, "skull_model")
from core import *
import cases as CS, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
STEPS = [("naive", "naive\n(skull ignored)"),
         ("layered_eq_flat", "Day 13 layered\nd_equiv (time)"),
         ("layered_run_flat", "true thickness,\nall 2800 m/s"),
         ("layered_eqdip_flat", "time + diploe\nthickness"),
         ("layered_peq_flat", "phase-equivalent\nthickness d_peq"),
         ("ct_assumed", "CT surfaces,\nassumed speeds"),
         ("ct", "CT skull\nmodel"),
         ("oracle", "oracle\n(full truth)")]
EXTRA = ["layered_dip_flat", "ct_nodip", "ct_brain1530", "column_true", "layered_peq_s1", "layered_peq_s3", "layered_peq_q1",
         "layered_eq_q1", "layered_peq_lin", "layered_eq_lin", "ct_flatout", "layered_spaneq_flat"]


def table(cs):
    rows = []
    for c in cs:
        if not (CACHE_SM / f"truth_{c}.npz").exists(): continue
        g = case_grid(c); t = truth_info(c); base = -np.angle(t["H"]); rt = m.ray_phases(medium(g)[0])
        for v in [s for s, _ in STEPS] + EXTRA:
            if v == "oracle": val, src = float(t["oracle_pct"]), "sim"
            elif v == "naive": val, src = predict_pct(c, m.naive_phases()), "sim"
            else:
                f = CACHE_SM / f"tr_{c}__{v}.npy"
                if f.exists(): val, src = predict_pct(c, -np.angle(np.load(f))), "sim"
                elif v in ("ct_flatout", "layered_peq_lin", "layered_eq_lin"): continue     # ray screen blind to these
                else: val, src = predict_pct(c, base + m.ray_phases(VARIANTS[v](g)[0]) - rt), "ray"
            rows.append(dict(case=c, variant=v, pct=val, source=src))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cs = CS.get(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
    d = table(cs); d.to_csv(SM / f"ladder_{tag}.csv", index=False)
    w = d.pivot(index="case", columns="variant", values="pct")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(w.round(1)); print(w.mean().round(1).to_string())
    print("share from sims:", d.groupby("variant").source.apply(lambda s: (s == "sim").mean()).round(2).to_string())
    means = [w[s].mean() for s, _ in STEPS]; n = len(w)
    fig, ax = plt.subplots(figsize=(13, 6))
    cols = ["#9e9e9e", "#d0632b", "#e8a33d", "#3a7bd5", "#1f4e9c", "#5aa469", "#2e7d32", "#222222"]
    ax.bar(range(len(STEPS)), means, color=cols)
    for i, (s, _) in enumerate(STEPS):
        ax.plot([i] * n, w[s].values, "o", ms=3, color="k", alpha=0.35)
        ax.text(i, means[i] + 1, f"{means[i]:.1f}", ha="center", fontsize=13, weight="bold")
    ax.set_xticks(range(len(STEPS))); ax.set_xticklabels([l for _, l in STEPS], fontsize=10.5)
    ax.set_ylabel("pressure at the 45 mm target (% of water)", fontsize=12)
    ax.set_title(f"Skull-model ladder, perfect (oracle) skull parameters, mean of {n} slices ({tag})", fontsize=13)
    ax.set_ylim(0, max(w.max()) + 8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(SM / f"ladder_{tag}.png", dpi=130)
