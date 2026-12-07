"""
N3 closed-loop: shared helpers (helmet timing, skull heating, plotting, CSV).

Helmet facts (v3.1 CAD): 594 PZT elements at 500 kHz, hemispherical shell R ~120 mm,
XYZ positioner +-20 mm, electronic steering used only inside +-5 mm blocks (<=5% gain loss).

Everything that is an assumption is marked ASSUMPTION and swept where it matters.
"""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
RES = HERE / "results"; RES.mkdir(exist_ok=True)

# ---------------- latency budget pieces (ms) ----------------
# ADC block: EEG amplifiers stream in small blocks (e.g. 1-4 ms at 1-5 kHz).
ADC_BLOCK_MS = 4.0                 # ASSUMPTION: 4 samples at 1 kHz per USB packet
TRANSFER_MS = 2.0                  # ASSUMPTION: USB/LSL transfer + OS jitter (Zrenner 2018 real-time system ~ few ms)
COMPUTE_MS = 1.0                   # feature + classifier on a laptop CPU, measured below where possible
STEER_TABLE_MS = 0.05              # ASSUMPTION: load 594 precomputed delays into the FPGA (tens of us)
STAGE_MOVE_MS = 500.0              # ASSUMPTION: 10 mm stage move at 20 mm/s; avoided by parking before the session
ACOUSTIC_TOF_MS = 120e-3 / 1500 * 1e3   # 120 mm path at ~1500 m/s = 0.08 ms


def write_csv(path, rows):
    rows = list(rows)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def skull_temp(on, dt_s, dT_ss_cont=3.0, tau_s=90.0):
    """Lumped first-order skull heating (same 90 s time constant as A08).
    on: array of 0/1 (stimulation on) sampled every dt_s.
    dT_ss_cont: steady-state rise if the protocol ran 100% of the time. ASSUMPTION (swept 1.5-6 C);
    the ITRUSST safety consensus (Aubry et al. 2023) treats <= 2 C as low risk.
    Returns temperature rise trace (C)."""
    a = np.exp(-dt_s / tau_s)
    T = np.empty(len(on)); x = 0.0
    for i, u in enumerate(on):
        x = a * x + (1 - a) * dT_ss_cont * u
        T[i] = x
    return T


def skull_temp_fast(on, dt_s, dT_ss_cont=3.0, tau_s=90.0):
    from scipy.signal import lfilter
    a = np.exp(-dt_s / tau_s)
    return lfilter([(1 - a) * dT_ss_cont], [1, -a], np.asarray(on, float))


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt


C_OFF = "#8a8f98"
C_CONT = "#d1564a"
C_ADAPT = "#2a7f62"
C_EEG = "#4a7bd1"
C_RAND = "#c99a2e"
