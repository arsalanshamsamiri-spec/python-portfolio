"""final test-set numbers (run once).  ./run.sh skull_model/final.py"""
import sys; sys.path.insert(0, "skull_model")
from core import *
import cases as CS, pandas as pd
import ladder as LD
SAME_PX = 10       # a model medium that differs from another in <= 10 pixels is treated as identical (no extra sim)


def phases_of(c, v, g):
    f = CACHE_SM / f"tr_{c}__{v}.npy"
    if f.exists(): return -np.angle(np.load(f)), "sim"
    # identical medium to the Day 13 model -> same TR phases
    base = CACHE_SM / f"tr_{c}__layered_eq_flat.npy"
    if base.exists() and (np.abs(build_variant(g, v)[0] - VARIANTS["layered_eq_flat"](g)[0]) > 1).sum() <= SAME_PX:
        return -np.angle(np.load(base)), "sim(=layered_eq_flat medium)"
    if v == "layered_eqdip_flat":
        p = CACHE_SM / f"tr_{c}__layered_peq_flat.npy"
        if p.exists() and (np.abs(build_variant(g, v)[0] - VARIANTS["layered_peq_flat"](g)[0]) > 1).sum() <= SAME_PX:
            return -np.angle(np.load(p)), "sim(=layered_peq_flat medium)"
    return None, None


METHODS = {"naive": None, "layered_day13": "layered_eq_flat", "sm_eqdip": "layered_eqdip_flat", "sm_peq": "layered_peq_flat",
           "ct": None, "oracle": None}
rows, PH = [], {}
BL = pd.read_csv(RESULTS / "baselines.csv") if (RESULTS / "baselines.csv").exists() else pd.DataFrame(columns=["slice", "method"])
BLMAP = {"layered_day13": "layered_true", "ct": "ct"}
for z, a in TEST:
    c = slice_name(z, a); g = case_grid(c); t = truth_info(c); bp = baseline_phases(z, a) if (PCACHE / f"base_{c}.npz").exists() else {}
    for meth, v in METHODS.items():
        if meth == "naive": ph, src = m.naive_phases(), "analytic"
        elif meth == "oracle": ph, src = -np.angle(t["H"]), "sim"
        elif meth == "ct":
            ph, src = (bp["ct"], "baseline_phases") if "ct" in bp else (None, None)
        else: ph, src = phases_of(c, v, g)
        if ph is None:
            b = BL[(BL.slice == c) & (BL.method == BLMAP.get(meth, meth))]
            if meth in BLMAP and len(b):
                rows.append(dict(slice=c, method=meth, at_target_pct=float(b.at_target_pct.iloc[0]), peak_pct=float(b.peak_pct.iloc[0]),
                                 shift_mm=float(b.shift_mm.iloc[0]), phase_source="results/baselines.csv (real fire)", scoring="real fire",
                                 thickness_mae_mm=0.0 if meth.startswith("layered") else np.nan))
            else: print("missing", c, meth)
            continue
        PH[f"{meth}__{c}"] = ph
        rows.append(dict(slice=c, method=meth, at_target_pct=round(predict_pct(c, ph), 2), peak_pct=np.nan, shift_mm=np.nan,
                         phase_source=src, scoring="reciprocity (true-slice transfer x phases)",
                         thickness_mae_mm=0.0 if meth.startswith(("layered", "sm_")) else np.nan))
# oracle-information ladder rungs that need no sim (ray screen), for the figure
lad = LD.table(CS.TESTN); lad.to_csv(SM / "ladder_test.csv", index=False)
for _, r in lad[lad.source == "ray"].iterrows():
    if r.variant in ("layered_run_flat", "column_true", "ct_assumed", "ct_nodip", "layered_peq_s1", "layered_peq_q1"):
        rows.append(dict(slice=r.case, method=f"ray_{r.variant}", at_target_pct=round(r.pct, 2), peak_pct=np.nan, shift_mm=np.nan,
                         phase_source="ray screen", scoring="reciprocity", thickness_mae_mm=0.0))
d = pd.DataFrame(rows)
f = RESULTS / "skull_model_test.csv"
if f.exists(): f.unlink()
write_rows("skull_model_test", d.to_dict("records"))
# validation phases for later ensembling
for c in CS.VAL:
    if not (CACHE_SM / f"truth_{c}.npz").exists(): continue
    g = case_grid(c)
    for meth in ("layered_day13", "sm_eqdip", "sm_peq"):
        ph, _ = phases_of(c, METHODS[meth], g)
        if ph is not None: PH[f"{meth}__val__{c}"] = ph
np.savez(SM / "test_phases.npz", **PH)
w = d.pivot(index="slice", columns="method", values="at_target_pct")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(w.round(1)); print(w.mean().round(2).to_string())
print("beats naive by >0:", (w.sub(w.naive, axis=0) > 0).sum().to_string())
