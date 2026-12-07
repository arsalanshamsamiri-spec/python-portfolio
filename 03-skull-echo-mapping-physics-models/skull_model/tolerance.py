"""noise tolerance (no sims): phases(noisy model) ~ phases(clean model) + ray(noisy) - ray(clean); scored through the
true transfer H by reciprocity.  ./run.sh skull_model/tolerance.py <caseset> [nseeds] [corr]"""
import sys; sys.path.insert(0, "skull_model")
from core import *
import cases as CS, pandas as pd
cs = [c for c in CS.get(sys.argv[1]) if (CACHE_SM / f"truth_{c}.npz").exists()]
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
CORR = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SIG = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
MODELS = {"eq": "layered_eq_flat", "peq": "layered_peq_flat", "eqdip": "layered_eqdip_flat", "eqspan": "layered_peq_flat",
          "eqdip:d_diploe": "layered_eqdip_flat", "eqdip:d_equiv": "layered_eqdip_flat"}
if len(sys.argv) > 4: MODELS = {k: MODELS[k] for k in sys.argv[4].split(",")}
rows = []
for c in cs:
    g = case_grid(c); t = truth_info(c); rt = m.ray_phases(medium(g)[0])
    naive = predict_pct(c, m.naive_phases())
    for mod, var in MODELS.items():
        mo, keys = (mod.split(":")[0], [mod.split(":")[1]]) if ":" in mod else (mod, None)
        clean = medium_from_params(noisy_params(g, mo, 0, 0), BONEKEY[mo]); rc = m.ray_phases(clean[0])
        f = CACHE_SM / f"tr_{c}__{var}.npy"
        base = -np.angle(np.load(f)) if f.exists() else -np.angle(t["H"]) + rc - rt
        for s in SIG:
            for k in range(NS if s > 0 else 1):
                p = noisy_params(g, mo, s, 1000 + k, CORR, keys)
                ph = base + m.ray_phases(medium_from_params(p, BONEKEY[mo])[0]) - rc
                rows.append(dict(case=c, model=mod, sigma=s, seed=k, pct=predict_pct(c, ph), naive=naive,
                                 base_is_sim=f.exists()))
d = pd.DataFrame(rows); d.to_csv(SM / f"tolerance_{sys.argv[1]}_c{CORR}{'_' + sys.argv[5] if len(sys.argv) > 5 else ''}.csv", index=False)
pc = d.groupby(["model", "sigma", "case"]).pct.mean().groupby(["model", "sigma"]).mean().unstack(0).round(1)
print("naive mean", round(d.groupby("case").naive.first().mean(), 1)); print(pc)
