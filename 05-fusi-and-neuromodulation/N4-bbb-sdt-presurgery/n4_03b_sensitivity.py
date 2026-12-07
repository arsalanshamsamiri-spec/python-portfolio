"""Sensitivity of the proposed controller (skull map + closed loop) to the main assumptions, hippocampus target."""
import json, numpy as np
import n4_03_controller as C
best = json.load(open(C.RES / "controller_mc.json"))["best_mapped"]
kw = dict(method="CL", k=best["k"], step=best["step"], need=best["need"], rx="B", mapped=True, cap_mi=best["cap_mi"], start_mi=0.3)
rows = []
def run(label, mod=None, nep=None, rx="B"):
    old = C.NEP
    if nep: C.NEP = nep
    s = C.draw("hippocampus_L", 4000)
    if mod: mod(s)
    k2 = dict(kw); k2["rx"] = rx
    op, dm, ph = C.evaluate(s, **k2)
    C.NEP = old
    r = dict(case=label, p_safe_open=round(float((op & ~dm).mean()), 3), p_damage=round(float(dm.mean()), 3), p_no_effect=round(float((~op & ~dm).mean()), 3))
    rows.append(r); print(r)
run("baseline")
run("receiver noise x4 (2 mPa/rtHz)", nep=2e-3)
run("receiver noise x10", nep=5e-3)
run("bubble responsiveness spread x2 (sigma_ln 0.24)", lambda s: s.__setitem__("g", np.exp(np.log(s["g"]) * 2)))
run("10x fewer bubbles in focus", lambda s: s.__setitem__("Nb", s["Nb"] / 10))
run("skull transmission spread x2 (sigma_ln 0.6)", lambda s: s.__setitem__("T", s["T0"] * np.exp(np.log(s["T"] / s["T0"]) * 2)))
run("damage threshold MI 0.7 instead of 0.8", lambda s: s.__setitem__("mi_dmg", s["mi_dmg"] - 0.1))
run("therapy elements as receivers", rx="A")
json.dump(rows, open(C.RES / "controller_sensitivity.json", "w"), indent=1)
