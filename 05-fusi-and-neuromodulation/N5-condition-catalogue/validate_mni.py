"""Map each catalogue MNI target into the ernie head (SimNIBS MNI2Conform_nonl warp)
and report the tissue label there. Sanity check that targets land in brain."""
import json, os, csv
import numpy as np, nibabel as nib
M = "/home/user/ernie/m2m_ernie"
warp = nib.load(f"{M}/toMNI/MNI2Conform_nonl.nii.gz")
W = np.asarray(warp.dataobj).squeeze()          # (X,Y,Z,3) subject coords per MNI voxel
inv = np.linalg.inv(warp.affine)
lab = nib.load(f"{M}/final_tissues.nii.gz")
L = np.asarray(lab.dataobj).squeeze(); linv = np.linalg.inv(lab.affine)
names = {0:"outside",1:"WM",2:"GM",3:"CSF",4:"bone",5:"scalp",6:"eyes",7:"compact bone",8:"spongy bone",9:"blood",10:"muscle"}
rows = json.load(open("conditions.json"))["rows"]
seen = {}; out = []
for r in rows:
    if r["mni_x"] == "": continue
    key = (r["target_name"], r["mni_x"], r["mni_y"], r["mni_z"])
    if key in seen: continue
    p = np.array([r["mni_x"], r["mni_y"], r["mni_z"], 1.0])
    v = np.round(inv @ p).astype(int)[:3]
    subj = W[v[0], v[1], v[2]]
    lv = np.round(linv @ np.r_[subj, 1])[:3].astype(int)
    t = int(L[tuple(lv)])
    # depth from scalp: distance to nearest non-brain-head voxel is costly; use distance to outside label
    seen[key] = 1
    out.append([r["target_name"], r["mni_x"], r["mni_y"], r["mni_z"], *np.round(subj,1), names.get(t,str(t))])
with open("mni_targets_in_ernie.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["target","mni_x","mni_y","mni_z","ernie_x","ernie_y","ernie_z","ernie_tissue"]); w.writerows(out)
from collections import Counter
print(Counter(o[-1] for o in out)); print(len(out))
for o in out:
    if o[-1] not in ("GM","WM"): print(o)
