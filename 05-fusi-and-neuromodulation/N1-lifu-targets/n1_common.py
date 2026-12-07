"""N1 LIFU targets: shared helpers (ernie loading, MNI->ernie mapping, target list, helmet layout).

Frames: everything is in ernie subject mm (RAS, canonical final_tissues affine).
Labels: 1 WM, 2 GM, 3 CSF, 4 bone, 5 scalp, 6 eyes, 7 compact bone, 8 spongy bone, 9 blood, 10 muscle.
Label 0 inside the head hull is treated as AIR (sinuses, airways).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage

M2M = Path("/home/user/ernie/m2m_ernie")
WORK = Path("/home/user/work/N1-lifu-targets")
OUT = WORK / "out"; OUT.mkdir(exist_ok=True)
CAD_CSV = Path("/mnt/project-files/science-fair/3d-model/SONIC-EEG-Ablate-v3.1/cad_element_layout.csv")

F0 = 500e3
C_W, RHO_W = 1500.0, 1000.0
EL_D_MM = 10.0
SHELL_R_MM = 120.0
MIN_WATER_GAP_MM = 8.0

# Acoustic properties (c m/s, rho kg/m3, alpha dB/cm at 500 kHz).
# c, rho from Day 6 PROPS (07_ernie_skull_focus.py; ITRUSST benchmark values, Aubry et al. 2022 JASA).
# alpha: Day 6 uses alpha0 * f^1.5 with alpha0 (dB/cm/MHz^1.5): bone 8, brain 0.6, scalp 0.8.
# At 0.5 MHz: bone 2.83, brain 0.21, scalp 0.28 dB/cm. Bone total attenuation is swept in the Monte Carlo
# (2-8 dB/cm at 0.5 MHz; Pinton et al. 2012 Med Phys report ~13 dB/cm total at 1 MHz incl. scattering).
F_MHZ = F0 / 1e6
PROPS = {
    0: (1500, 1000, 0.0022), 1: (1546, 1046, 0.6), 2: (1546, 1046, 0.6), 3: (1504, 1007, 0.0022),
    4: (2800, 1850, 8.0), 5: (1610, 1090, 0.8), 6: (1532, 1010, 0.1), 7: (2800, 1850, 8.0),
    8: (2300, 1700, 8.0), 9: (1578, 1050, 0.2), 10: (1588, 1090, 0.8), 11: (343, 1.2, 0.0),  # 11 = air
}
BONE = (4, 7, 8)


def alpha_np_per_m(label_alpha0):
    """dB/cm/MHz^1.5 -> Np/m at F0."""
    return label_alpha0 * F_MHZ ** 1.5 * 100 / 8.686


def load_ernie():
    img = nib.as_closest_canonical(nib.load(str(M2M / "final_tissues.nii.gz")))
    lab = np.asarray(img.dataobj).squeeze().astype(np.int16)
    head = ndimage.binary_fill_holes(ndimage.binary_closing(lab > 0, iterations=3))
    lab = lab.copy()
    lab[(lab == 0) & head] = 11          # air inside the head (sinuses, airway)
    return lab, img.affine


def mni_to_subject(mni_xyz):
    """Map MNI mm -> ernie subject mm using SimNIBS' MNI2Conform_nonl deformation field."""
    d = nib.load(str(M2M / "toMNI" / "MNI2Conform_nonl.nii.gz"))
    data = np.asarray(d.dataobj).squeeze()
    inv = np.linalg.inv(d.affine)
    mni = np.atleast_2d(mni_xyz).astype(float)
    vox = (inv @ np.c_[mni, np.ones(len(mni))].T)[:3]
    out = np.stack([ndimage.map_coordinates(data[..., i], vox, order=1) for i in range(3)], 1)
    return out


def subj_to_vox(xyz, aff):
    inv = np.linalg.inv(aff)
    xyz = np.atleast_2d(xyz)
    return (inv @ np.c_[xyz, np.ones(len(xyz))].T)[:3].T


def vox_to_subj(v, aff):
    v = np.atleast_2d(v)
    return (aff @ np.c_[v, np.ones(len(v))].T)[:3].T


# ----------------------------------------------------------------------------------------------
# Targets. MNI coordinates (mm). "src" = where the coordinate comes from. Coordinates marked
# "approx." are typical published DBS/neuroimaging coordinates rounded to the mm; they are
# meant as representative, not patient-specific, targets. Dose = literature in-situ Isppa (W/cm2)
# and duty cycle used for that target (or the nearest analogue).
# ----------------------------------------------------------------------------------------------
# Standard dose families (literature):
#  "Chou"  : 650 kHz, 10 Hz PRF, 5% duty, Isppa 14.4 W/cm2 derated, 30 s on/off, 10-20 min
#            (Chou et al. 2024 Brain Stim, amygdala; Peng 2024 NAcc and Deveney 2024 VIM same family)
#  "Riis"  : 1.0 MPa in situ (~31 W/cm2), 30 ms pulses every 4 s (0.8% duty), 650 kHz
#            (Riis et al. 2023 J Med Case Rep, subcallosal cingulate)
#  "Legon" : 1 kHz PRF, 36% duty, Isppa ~4-7 W/cm2 (In et al. 2024 posterior insula 4.2 W/cm2;
#            Legon et al. 2018 Hum Brain Mapp thalamus)
#  "Bancel": 650 kHz, Isppa 19.8 W/cm2, 5-33% duty (Bancel et al. 2024, VIM essential tremor)
#  "TBS"   : 500 kHz theta-burst, Isppa 10-20 W/cm2, 5-15% duty (Zeng et al. 2024 motor cortex)
DOSE = {
    "Chou": dict(isppa=14.4, duty=0.05, on_s=600, ref="Chou et al. 2024 (Brain Stim)"),
    "Riis": dict(isppa=31.0, duty=0.008, on_s=600, ref="Riis et al. 2023 (J Med Case Rep)"),
    "Legon": dict(isppa=4.2, duty=0.36, on_s=100, ref="In et al. 2024; Legon et al. 2018"),  # 600 s at 1 s on / 5 s off -> 100 s on
    "Bancel": dict(isppa=19.8, duty=0.10, on_s=600, ref="Bancel et al. 2024; Deveney et al. 2024"),
    "TBS": dict(isppa=20.0, duty=0.10, on_s=80, ref="Zeng et al. 2024"),
}

TARGETS = [
    # name, MNI (x,y,z), condition, dose family, coordinate source
    ("sgACC (posterior SCC)", (0, 26, -8), "Depression", "Riis", "Riis et al. 2023"),
    ("pregenual ACC", (0, 34, 3), "Depression", "Riis", "Riis et al. 2023"),
    ("sgACC (Fox seed) R", (6, 16, -10), "Depression", "Riis", "Fox et al. 2012"),
    ("Medial PFC", (0, 50, 10), "Depression", "Chou", "approx. (Schachtner 2024 aMPFC)"),
    ("DLPFC L", (-38, 44, 26), "Depression (cortical)", "TBS", "Fox et al. 2012"),
    ("Nucleus accumbens L", (-10, 12, -8), "OCD / addiction", "Chou", "approx. (Peng et al. 2024)"),
    ("Nucleus accumbens R", (10, 12, -8), "OCD / addiction", "Chou", "approx."),
    ("VC/VS L", (-12, 14, -2), "OCD", "Chou", "approx. (Chou et al. 2024 Neuromodulation)"),
    ("VC/VS R", (12, 14, -2), "OCD", "Chou", "approx."),
    ("Lateral OFC R", (28, 34, -14), "OCD", "Chou", "approx."),
    ("Caudate head L", (-12, 12, 10), "OCD", "Chou", "approx."),
    ("pre-SMA", (0, 10, 58), "OCD / Tourette", "TBS", "approx."),
    ("Anterior insula L", (-34, 18, 2), "Addiction / craving", "Chou", "approx."),
    ("VTA", (2, -16, -10), "Addiction", "Chou", "approx."),
    ("dACC", (4, 20, 34), "Chronic pain", "Legon", "approx. (Strohman/Legon 2024)"),
    ("Posterior insula L", (-38, -16, 8), "Chronic pain", "Legon", "approx. (In et al. 2024)"),
    ("Posterior insula R", (38, -16, 8), "Chronic pain", "Legon", "approx."),
    ("Posterior thalamus (pulvinar) L", (-16, -28, 6), "Chronic pain", "Chou", "approx."),
    ("VPL thalamus R", (16, -20, 4), "Chronic pain", "Chou", "approx. (Badran et al. 2020)"),
    ("PAG", (0, -30, -10), "Chronic pain", "Chou", "approx."),
    ("Amygdala L", (-24, -4, -18), "Anxiety / PTSD", "Chou", "approx. (Chou et al. 2024)"),
    ("Amygdala R", (24, -4, -18), "Anxiety / PTSD", "Chou", "approx. (Hoang-Dang 2024)"),
    ("VIM thalamus L", (-14, -18, 2), "Essential tremor", "Bancel", "approx. (Bancel 2024)"),
    ("VIM thalamus R", (14, -18, 2), "Essential tremor", "Bancel", "approx."),
    ("STN L", (-12, -13, -6), "Parkinson's", "Chou", "approx. (Horn 2017 DISTAL)"),
    ("STN R", (12, -13, -6), "Parkinson's", "Chou", "approx."),
    ("GPi L", (-20, -6, -4), "Parkinson's / dystonia", "Chou", "approx."),
    ("GPi R", (20, -6, -4), "Parkinson's / dystonia", "Chou", "approx."),
    ("Anterior thalamic nucleus L", (-6, -6, 10), "Epilepsy", "Chou", "approx. (SANTE DBS target)"),
    ("Anterior thalamic nucleus R", (6, -6, 10), "Epilepsy", "Chou", "approx."),
    ("Centromedian thalamus L", (-10, -20, 0), "Epilepsy (generalised)", "Chou", "approx."),
    ("Hippocampus body L", (-28, -24, -12), "Epilepsy / Alzheimer's", "Chou", "approx."),
    ("Hippocampus body R", (28, -24, -12), "Epilepsy / Alzheimer's", "Chou", "approx."),
    ("Entorhinal cortex L", (-24, -8, -30), "Alzheimer's", "Chou", "approx."),
    ("Nucleus basalis of Meynert L", (-14, -2, -8), "Alzheimer's", "Chou", "approx."),
    ("Precuneus / PCC", (0, -52, 28), "Alzheimer's", "Chou", "approx. (Lord et al. 2024)"),
    ("M1 hand L", (-37, -21, 58), "Stroke rehab", "TBS", "Mayka et al. 2006"),
    ("Habenula L", (-3, -25, 2), "Depression", "Chou", "approx."),
    ("Auditory cortex L (Heschl)", (-46, -20, 8), "Tinnitus", "Chou", "approx."),
    ("LGN L", (-22, -26, -6), "Vision research", "Chou", "approx. (Martin et al. 2024)"),
    ("Dentate nucleus R", (14, -56, -34), "Ataxia / stroke", "Chou", "approx."),
    ("Lateral hypothalamus", (-6, -10, -10), "Obesity / sleep", "Chou", "approx."),
]
