import sys; sys.path.insert(0, "skull_model")
from core import *
import time
name = sys.argv[1]; g = case_grid(name)
# sanity: my layered_eq_flat == Day 13 layered_medium
t = m.true_layers(g); full = np.stack([np.interp(np.arange(NY), m.ELEM_COLS, t[:, k]) for k in (0, 1, 3)], 1)
c1 = m.layered_medium(full[:, 0], full[:, 1], full[:, 2])[0]; c2 = VARIANTS["layered_eq_flat"](g)[0]
print("layered mismatch px:", (np.abs(c1 - c2) > 1).sum(), flush=True)
t0 = time.time(); ti = truth_info(name); print("truth", ti["oracle_pct"], ti["K"], time.time() - t0, flush=True)
H = run_variant(name, "ct")
for lab, ph in [("naive", m.naive_phases()), ("ct", -np.angle(H))]:
    st = evaluate(g, ph); print(lab, "real", st, "pred", predict_pct(name, ph), flush=True)
