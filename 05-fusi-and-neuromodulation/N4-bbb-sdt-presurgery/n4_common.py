"""N4 shared constants. SONIC-EEG v3.1 helmet, drug-door / sonodynamic / pre-surgery modes."""
from pathlib import Path
import numpy as np

WORK = Path("/home/user/work/N4")
FIG = WORK / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RES = WORK / "results"; RES.mkdir(parents=True, exist_ok=True)
ERNIE = Path("/home/user/ernie/m2m_ernie")
CAD_CSV = Path("/mnt/project-files/science-fair/3d-model/SONIC-EEG-Ablate-v3.1/cad_element_layout.csv")

F0 = 0.5e6                 # Hz, helmet frequency
SQF = np.sqrt(F0 / 1e6)
GAIN_V31 = 129.0           # v3.1 on-axis focal gain in water (v3.1 README, Rayleigh model)
SHELL_R = 120.0            # mm
EL_D_MM = 10.0
N_EL = 594

# Thresholds (MI = PNP[MPa]/sqrt(f[MHz]))
MI_OPEN = 0.46             # McDannold et al. 2008 UMB: BBB opening threshold with Optison/Definity, 0.26-2 MHz
MI_DANGER = 0.8            # Day 15 assumption (rodent literature round number)
P_OPEN = MI_OPEN * SQF     # 0.325 MPa at 500 kHz
P_DANGER = MI_DANGER * SQF # 0.566 MPa

# Tissue
RHO, C = 1040.0, 1540.0
ALPHA_BRAIN_DB_CM_MHZ = 0.6   # Goss 1978 / Duck 1990 compilation, brain ~0.6 dB/cm/MHz
NP_PER_DB = 1 / 8.686

# Targets in MNI (mm)
TARGETS = {
    "hippocampus_L": dict(mni=(-28, -22, -14), use="Alzheimer anti-amyloid antibody (Rezai 2024 included hippocampus)"),
    "tumour_margin_R": dict(mni=(32 - 10.6, -14, 40 + 10.6), use="GBM margin: chemo / antibody / sonobiopsy"),  # 15 mm from centre, medial-superior
    "putamen_L": dict(mni=(-26, -4, 2), use="Parkinson AAV gene therapy (e.g. GDNF/AADC)"),
}
TUMOUR_CENTRE_MNI = (32.0, -14.0, 40.0)   # v3.1 CAD tumour (sonic_eeg_ablate.py)

COL = {"hippocampus_L": "#3a6ea5", "tumour_margin_R": "#c0392b", "putamen_L": "#2a9d8f"}
NICE = {"hippocampus_L": "Hippocampus (AD)", "tumour_margin_R": "Tumour margin (GBM)", "putamen_L": "Putamen (PD gene therapy)"}
