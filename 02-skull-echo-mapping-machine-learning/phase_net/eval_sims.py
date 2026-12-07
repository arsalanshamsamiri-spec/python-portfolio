"""Run focusing sims.  ./run.sh phase_net/eval_sims.py val <method> <ck_tag|naive> [alpha] [worker nworkers]
                      ./run.sh phase_net/eval_sims.py test <method> <ck_tag> [alpha] [worker nworkers]
val: 13 ernie_val slices -> phase_net/val_sims.csv ; test: 12 TEST slices -> phase_net/test_sims_<method>.csv
Phases are saved to phase_net/phases_<set>_<method>.npz"""
import sys, csv, time
from pathlib import Path
import numpy as np
from common import *
from phase_net.model import predict, naive_phases

HERE2 = Path(__file__).resolve().parent
st, method, src = sys.argv[1], sys.argv[2], sys.argv[3]
alpha = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
w, nw = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)

if st == "val":
    items = [(f"e{z}_{a}", z, a) for z, a in val_ernie()]
else:
    items = [(slice_name(z, a), z, a) for z, a in TEST]
items = items[w::nw]
out = HERE2 / (f"val_sims.csv" if st == "val" else f"test_sims.csv")
for name, z, a in items:
    t0 = time.time()
    if src == "naive":
        ph = naive_phases()
    else:
        if st == "val":
            d = load(name); ech = {k[5:]: d[k] for k in d if k.startswith("echo_")}
        else:
            ech = {k: test_echoes(z, a, k) for k in ("pw1200", "bb0")}
        ph = predict(ech, HERE2 / f"ck_{src}.pt", alpha)
    r = evaluate(get_slice(z, a), ph)
    row = dict(set=st, slice=name, method=method, at_target_pct=round(r["at_target_pct"], 2),
               peak_pct=round(r["peak_pct"], 2), shift_mm=round(r["shift_mm"], 2))
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row));
        if new: wr.writeheader()
        wr.writerow(row)
    with open(HERE2 / f"phases_{st}.csv", "a") as fh:
        fh.write(f"{method},{name}," + ",".join(f"{v:.5f}" for v in ph) + "\n")
    print(row, f"{time.time()-t0:.0f}s", flush=True)
