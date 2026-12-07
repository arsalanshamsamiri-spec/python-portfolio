"""Validation of the ray-transmission model: a small near-normal patch toward Oz (like the Day 9 48 mm patch)."""
import json, numpy as np
from n4_01_anatomy import *
oz = [l for l in open(ERNIE / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv") if l.strip().endswith(",Oz")][0]
ozp = np.array(oz.split(",")[1:4], float); cen = np.array(mni2sub((0, -20, 10)))
res = {}
for depth in (25, 35, 45):
    tgt = ozp + depth * (cen - ozp) / np.linalg.norm(cen - ozp)
    ax = (ozp - tgt) / np.linalg.norm(ozp - tgt)
    T, dsk, th, U = trace(tgt, ax)
    cosang = U @ ax
    patch = cosang > np.cos(np.arcsin(24 / SHELL_R))     # 48 mm aperture at 120 mm
    res[depth] = dict(T_patch=round(float(T[patch].mean()), 3), n=int(patch.sum()), skull_mm=round(float(dsk[patch].mean()), 1),
                      inc=round(float(np.nanmedian(th[patch])), 1))
    print(depth, res[depth])
json.dump(res, open(RES / "validation_patch_T.json", "w"))
