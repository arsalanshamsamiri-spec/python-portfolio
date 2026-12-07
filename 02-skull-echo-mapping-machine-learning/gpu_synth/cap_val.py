"""upper bound on validation: skull_model with TRUE params (d_water, d_soft, d_peq) -> GPU TR -> reciprocity at_target"""
import sys; sys.path.insert(0, "gpu_synth")
from phases import *
import train as TRN
ids = data_ids("ernie_val")
P = [TRN.cached_params(f"kw_{i}", lambda i=i: get_slice(*TRN.ernie_zA(i))) for i in ids]
ph = model_phases(P)
r = [(pct(H_val(i), NAIVE), pct(H_val(i), p), pct(H_val(i), -np.angle(H_val(i)))) for i, p in zip(ids, ph)]
for i, x in zip(ids, r): print(i, np.round(x, 1))
print("mean naive / true-param model / oracle", np.round(np.mean(r, 0), 2))
