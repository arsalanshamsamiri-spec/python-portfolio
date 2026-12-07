"""
R4 (reach_cost): bill of materials for a research prototype of the v3.1 helmet, three build options, and what
each option costs in reach (R1 ray model) and treatment time (A08 lumped skull-heating model, rescaled).
Prices: low/high USD estimates. Where a vendor publishes no price (Verasonics, Imasonic, Brain Products...)
the row says "estimate, quote-only". Saves bom.csv, budget_configs.csv, figures/budget_stacked.png
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent; FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 13})

# (category, item, unit_low, unit_high, qty_rule, basis)
#   qty_rule: "el" = number of elements, "ch64" = boards of 64 channels, number = fixed
ITEMS = [
 ("Transducer array", "500 kHz PZT element, 10 mm disc (PZ36/PZT-4 class), matching layer, 3D-printed holder, coax", 100, 180, "el",
  "estimate: in-house build as Michigan does (sintered PZT + 3D-printed housings, Lu et al. 2021); PZT discs ~$15-40 each from catalogue suppliers"),
 ("Transducer array", "Hemispherical shell (SLA/nylon print, R 120 mm, 75 deg) + 14 EEG sleeves", 6000, 15000, 1, "estimate: large-format print + machining"),
 ("Therapy pulsers", "kV half-bridge MOSFET pulser channel (2 HV FETs, isolated gate driver, tuning inductor, HV caps, T/R protection, PCB share)", 150, 250, "el",
  "estimate from component prices; topology = Hall & Cain 2006 512-ch half-bridge MOSFET amplifier (Williams et al. 2023 review); Michigan drives elements at up to 3.5 kV, 20 A (Lu et al. 2021)"),
 ("Therapy pulsers", "FPGA timing/control board (64 ch, 10 ns timing)", 1000, 2500, "ch64", "estimate: low-cost FPGA boards as in Hall & Cain / Lu 2021 (MATLAB over USB)"),
 ("Therapy pulsers", "Programmable HV DC supplies (0-3 kV) + capacitor banks", 15000, 30000, 1, "estimate, catalogue HV supplies; Maxwell et al. 2017 used ~9 mF banks"),
 ("Therapy pulsers", "Racks, enclosures, cooling, HV cabling and connectors (6 x 128-ch modules)", 8000, 15000, 1, "estimate"),
 ("Receive / bubble mapping", "128-channel receive (4 x 32-ch ultrasound AFE boards + FPGA capture) on a subset of elements via T/R switches", 15000, 30000, 1,
  "estimate: TI AFE58xx-class evaluation boards; alternative: Verasonics Vantage 256 (quote-only, roughly $250-400k, estimate)"),
 ("EEG", "64-channel research EEG amplifier + cap and electrodes", 35000, 60000, 1, "estimate, quote-only (Brain Products actiCHamp Plus / g.tec class)"),
 ("Water system", "Chiller, membrane degasser + vacuum pump, pumps, DO/temperature sensors, coupling bladder, reservoir", 11000, 22000, 1, "estimate, catalogue parts"),
 ("Positioning", "XYZ motorised stage +-20 mm (3 axes + controller)", 8000, 20000, 1, "estimate, catalogue precision stages"),
 ("Positioning", "Support arm, frame, head fixation, patient chair interface", 10000, 25000, 1, "estimate"),
 ("Compute", "GPU workstation (aberration correction, PAM beamforming, k-Wave planning)", 10000, 20000, 1, "estimate"),
 ("Safety & calibration", "Fibre-optic hydrophone for >20 MPa focal calibration", 60000, 100000, 1, "estimate, quote-only (fibre-optic probe hydrophone class)"),
 ("Safety & calibration", "Needle hydrophone + preamp (low-pressure field maps)", 8000, 15000, 1, "estimate"),
 ("Safety & calibration", "Hardware interlocks: independent watchdog, e-stops, HV monitor, water-temperature cut-out, thermocouples/IR camera", 10000, 25000, 1, "estimate"),
 ("Safety & calibration", "Test tank, gel phantoms, ex vivo skull caps", 10000, 20000, 1, "estimate"),
 ("Integration", "PCB spins, machining, cables, spares", 30000, 60000, 1, "estimate"),
]
CONFIGS = {"594 el (v3.1 as designed)": 594, "384 el (thinned)": 384, "256 el (Michigan-2016 count)": 256}
CONTINGENCY = 0.15
LABOUR = (150000, 180000)    # one engineer-year (estimate)

bom = []; tot = {}
for cname, nel in CONFIGS.items():
    tl = th = 0; cat = {}
    for c, it, lo, hi, q, basis in ITEMS:
        qty = nel if q == "el" else (int(np.ceil(nel / 64)) if q == "ch64" else q)
        bom.append(dict(config=cname, category=c, item=it, qty=qty, unit_low_usd=lo, unit_high_usd=hi,
                        total_low_usd=lo * qty, total_high_usd=hi * qty, basis=basis))
        tl += lo * qty; th += hi * qty
        cat[c] = cat.get(c, 0) + (lo + hi) / 2 * qty
    cl, ch = tl * CONTINGENCY, th * CONTINGENCY
    bom.append(dict(config=cname, category="Contingency", item="15% contingency", qty=1, unit_low_usd=round(cl), unit_high_usd=round(ch),
                    total_low_usd=round(cl), total_high_usd=round(ch), basis="assumption"))
    bom.append(dict(config=cname, category="Labour (optional)", item="1 engineer-year to build and test", qty=1, unit_low_usd=LABOUR[0],
                    unit_high_usd=LABOUR[1], total_low_usd=LABOUR[0], total_high_usd=LABOUR[1], basis="estimate; zero if built by an academic lab with existing staff"))
    cat["Contingency"] = (cl + ch) / 2; cat["Labour (optional)"] = sum(LABOUR) / 2
    tot[cname] = dict(nel=nel, hw_low=tl + cl, hw_high=th + ch, all_low=tl + cl + LABOUR[0], all_high=th + ch + LABOUR[1], cat=cat)

# commercial route for comparison (not under budget)
COMM = [("Transducer array", "Commercial custom 594-element 500 kHz array (Imasonic/Sonic Concepts class)", 700, 1200, 594, "estimate, quote-only"),
        ("Receive / bubble mapping", "3 x Verasonics Vantage 256 (receive + low-voltage drive)", 250000, 400000, 3, "estimate, quote-only; README v3.1 used ~$220k each"),
        ("Therapy pulsers", "in-house kV pulsers still needed (Verasonics cannot drive kV)", 150, 250, 594, "as above")]
for c, it, lo, hi, q, b in COMM:
    bom.append(dict(config="commercial route 594 el (for comparison)", category=c, item=it, qty=q, unit_low_usd=lo, unit_high_usd=hi,
                    total_low_usd=lo * q, total_high_usd=hi * q, basis=b))
keys = list(bom[0].keys())
with open(OUT / "bom.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(bom)
comm_core = sum(r["total_low_usd"] for r in bom if r["config"].startswith("commercial")), sum(r["total_high_usd"] for r in bom if r["config"].startswith("commercial"))
shared_lo = sum(lo * q for c, it, lo, hi, q, b in ITEMS if q not in ("el", "ch64") and c not in ("Transducer array", "Receive / bubble mapping"))
shared_hi = sum(hi * q for c, it, lo, hi, q, b in ITEMS if q not in ("el", "ch64") and c not in ("Transducer array", "Receive / bubble mapping"))
comm_total = ((comm_core[0] + shared_lo) * 1.15, (comm_core[1] + shared_hi) * 1.15)
print(f"commercial route (no labour): ${comm_total[0]/1e6:.2f}M - ${comm_total[1]/1e6:.2f}M")

# ---- reach + time per config ----
summ = list(csv.DictReader(open(OUT / "reach_summary.csv")))
tum = json.load(open(OUT / "tumour_pel.json"))   # element pressure at the A02 tumour site, central model, per array
cfg_rows = []
for cname, d in tot.items():
    tag = f"n{d['nel']}"
    s = [r for r in summ if r["array"] == tag and r["params"] == "central" and r["scenario"].startswith("A")]
    s = s[0] if s else {}
    p = tum.get(tag)
    # A08 lumped skull model: time at fixed skull rise scales as N * p_el^2 (A08: 7.6 min at 10 pulses/spot, p_el 0.603 MPa, N 594, skull +5.3 C)
    t10 = 7.6 * (d["nel"] / 594) * (p / 0.603) ** 2 if p else None
    cfg_rows.append(dict(config=cname, elements=d["nel"], hardware_usd_low=round(d["hw_low"], -3), hardware_usd_high=round(d["hw_high"], -3),
                         with_labour_usd_low=round(d["all_low"], -3), with_labour_usd_high=round(d["all_high"], -3),
                         pct_brain_intrinsic_at_1MPa=s.get("pct_intrinsic_le_1.0MPa"), pct_brain_nanodroplet_at_1MPa=s.get("pct_nanodroplet_le_1.0MPa"),
                         pct_brain_intrinsic_at_1_5MPa=s.get("pct_intrinsic_le_1.5MPa"), pct_brain_nanodroplet_at_1_5MPa=s.get("pct_nanodroplet_le_1.5MPa"),
                         tumour_site_element_MPa_intrinsic=round(p, 3) if p else None,
                         tumour_3cm_minutes_10pps=round(t10, 1) if t10 else None, tumour_3cm_minutes_50pps=round(5 * t10, 1) if t10 else None,
                         tumour_site_element_MPa_nanodroplet=round(tum[tag + "_nd"], 3),
                         tumour_3cm_minutes_10pps_nanodroplet=round(7.6 * (d["nel"] / 594) * (tum[tag + "_nd"] / 0.603) ** 2, 1),
                         tumour_3cm_minutes_50pps_nanodroplet=round(5 * 7.6 * (d["nel"] / 594) * (tum[tag + "_nd"] / 0.603) ** 2, 1)))
cfg_rows.append(dict(config="commercial route 594 el", elements=594, hardware_usd_low=round(comm_total[0], -3), hardware_usd_high=round(comm_total[1], -3)))
with open(OUT / "budget_configs.csv", "w", newline="") as f:
    k = list(cfg_rows[0].keys()); w = csv.DictWriter(f, fieldnames=k); w.writeheader(); w.writerows(cfg_rows)
for r in cfg_rows:
    print(r)

# ---- stacked bar ----
cats = ["Transducer array", "Therapy pulsers", "Receive / bubble mapping", "EEG", "Water system", "Positioning", "Compute",
        "Safety & calibration", "Integration", "Contingency", "Labour (optional)"]
cols = ["#1f5fa8", "#d1453b", "#7a4fb0", "#2e9d4a", "#3fb4c9", "#e8a317", "#8c8c8c", "#b5651d", "#c7c7c7", "#e6e6e6", "#ffffff"]
fig, ax = plt.subplots(figsize=(13, 7.5))
names = list(tot.keys())
bottom = np.zeros(len(names))
for c, col in zip(cats, cols):
    v = np.array([tot[n]["cat"].get(c, 0) for n in names]) / 1e3
    ax.bar(names, v, bottom=bottom, color=col, edgecolor="k", lw=0.6, label=c, hatch="//" if c.startswith("Labour") else None)
    bottom += v
for i, n in enumerate(names):
    ax.text(i, bottom[i] + 15, f"${bottom[i]/1e3:.2f}M\n(hardware ${(tot[n]['hw_low']+tot[n]['hw_high'])/2/1e6:.2f}M)", ha="center", fontsize=12)
ax.axhline(1000, ls="--", c="k"); ax.text(2.45, 1010, "$1M budget", ha="right")
ax.set_ylabel("cost (thousand USD, midpoint of estimate)"); ax.set_ylim(0, 1150)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([f"{n}\nbrain reach*: {float(r['pct_brain_intrinsic_at_1MPa']):.0f}% alone,\n{float(r['pct_brain_nanodroplet_at_1MPa']):.0f}% with nanodroplets\n3 cm tumour (droplets):\n{r['tumour_3cm_minutes_10pps_nanodroplet']}-{r['tumour_3cm_minutes_50pps_nanodroplet']} min"
                    for n, r in zip(names, cfg_rows)], fontsize=10.5)
ax.set_title("All three in-house builds fit under $1M; cutting elements saves\nonly ~$0.15M but costs most of the reach", fontsize=14)
ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.text(0.01, 0.01, "*element limit 1.0 MPa, central skull model, helmet re-seated per target; times = A08 lumped skull model, 10-50 pulses/spot", fontsize=9.5)
fig.tight_layout(rect=[0, 0.03, 1, 1]); fig.savefig(FIG / "budget_stacked.png", dpi=200); plt.close(fig)
