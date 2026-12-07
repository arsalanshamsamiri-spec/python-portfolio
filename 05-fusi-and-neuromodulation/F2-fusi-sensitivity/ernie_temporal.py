"""Skull thickness under the temporal windows of ernie (for the v4 2 MHz row-column arrays)."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
img = nib.as_closest_canonical(nib.load("/home/user/ernie/m2m_ernie/final_tissues.nii.gz"))
L = np.asarray(img.dataobj).astype(np.uint8).squeeze()
aff = img.affine
BONE = np.isin(L,[4,7,8]); BRAIN = np.isin(L,[1,2,3])
head = ndi.binary_fill_holes(L>0)
_, ind = ndi.distance_transform_edt(head, return_indices=True); ind = ind.astype(np.int16)
gm = L==2; surf = gm & ndi.binary_dilation(np.isin(L,[3,4,7,8]))
pts = np.argwhere(surf)
# temporal window: classic location just above the zygomatic arch, in front of/above the ear.
# use EEG positions T7/T8 (10-10) in subject space as the window centres
import csv
pos = {}
for r in csv.reader(open("/home/user/ernie/m2m_ernie/eeg_positions/EEG10-10_UI_Jurak_2007.csv")):
    try: pos[r[4] if len(r)>4 else r[-1]] = np.array([float(r[1]),float(r[2]),float(r[3])])
    except Exception: pass
print([k for k in pos][:10])
inv = np.linalg.inv(aff)
res = {}
for name in ["T7","T8"]:
    v = (inv @ np.r_[pos[name],1])[:3]
    # T7/T8 sit ~2 cm above the classic window; move 15 mm inferior
    v[2] -= 15
    q = ind[:, pts[:,0], pts[:,1], pts[:,2]].T.astype(float)   # nearest scalp point for each cortex point
    sel = np.linalg.norm(q - v, axis=1) < 16                     # cortex whose nearest scalp point is under a 32 mm aperture
    P = pts[sel].astype(float); Q = q[sel]
    s = np.linspace(0,1,300)
    PP = P[:,None,:] + (Q-P)[:,None,:]*s[None,:,None]
    Pi = np.clip(np.round(PP).astype(int),0,np.array(L.shape)-1)
    th = BONE[Pi[...,0],Pi[...,1],Pi[...,2]].mean(1)*np.linalg.norm(Q-P,axis=1)
    res[name] = th
    print(name, "n", sel.sum(), "bone mm pct 10/50/90:", np.percentile(th,[10,50,90]).round(2))
np.savez("ernie_temporal_thickness.npz", **res)
