"""Ernie geometry: per brain-surface voxel, depth from scalp and skull thickness along the shortest path
to the scalp (where a probe on the helmet would sit). Also a coronal slice map for the heatmap."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
img = nib.as_closest_canonical(nib.load("/home/user/ernie/m2m_ernie/final_tissues.nii.gz"))
L = np.asarray(img.dataobj).astype(np.uint8).squeeze()
print(L.shape, img.header.get_zooms())
BONE = np.isin(L, [4,7,8]); BRAIN = np.isin(L,[1,2,3])
head = L > 0
head = ndi.binary_fill_holes(head)
dist, ind = ndi.distance_transform_edt(head, return_indices=True)
ind = ind.astype(np.int16)
def bone_along(pts):
    """pts (n,3) voxel coords inside; count bone mm along straight line to nearest outside voxel."""
    q = ind[:, pts[:,0], pts[:,1], pts[:,2]].T.astype(float)
    p = pts.astype(float)
    ns = 400
    s = np.linspace(0, 1, ns)
    th = np.zeros(len(p)); tot = np.linalg.norm(q-p, axis=1)
    for k in range(0, len(p), 5000):
        P = p[k:k+5000,None,:] + (q[k:k+5000]-p[k:k+5000])[:,None,:]*s[None,:,None]
        Pi = np.clip(np.round(P).astype(int), 0, np.array(L.shape)-1)
        b = BONE[Pi[...,0],Pi[...,1],Pi[...,2]]
        th[k:k+5000] = b.mean(1)*tot[k:k+5000]
    return th, tot
# brain surface voxels (cortex next to CSF/bone), helmet coverage: above the level 15 mm below the nasion-ish (use top 60% of brain z-range)
gm = L==2
surf = gm & ndi.binary_dilation(np.isin(L,[3,4,7,8]), iterations=1)
zr = np.where(BRAIN.any((0,1)))[0]; zcut = zr[0] + 0.40*(zr[-1]-zr[0])
pts = np.argwhere(surf)
pts = pts[pts[:,2] > zcut]
rng = np.random.default_rng(0); pts = pts[rng.choice(len(pts), min(40000,len(pts)), replace=False)]
th, tot = bone_along(pts)
np.savez("ernie_surface_thickness.npz", thick=th, depth=tot)
print("surface-cortex skull thickness mm: pct 5,25,50,75,95 =", np.percentile(th,[5,25,50,75,95]).round(2), "min/max", th.min().round(1), th.max().round(1))
print("cortex depth from scalp mm pct:", np.percentile(tot,[5,50,95]).round(1))
# coronal slice through the central sulcus region: y index at brain centre + 0
yr = np.where(BRAIN.any((0,2)))[0]; yc = int(yr[0] + 0.45*(yr[-1]-yr[0]))
sl_pts = np.argwhere(BRAIN[:, yc, :] )
P3 = np.stack([sl_pts[:,0], np.full(len(sl_pts), yc), sl_pts[:,1]], 1)
th_s, tot_s = bone_along(P3)
np.savez("ernie_slice.npz", labels=L[:, yc, :], pts=sl_pts, thick=th_s, depth=tot_s, yc=yc)
print("slice y", yc, "n", len(sl_pts), "thick pct", np.percentile(th_s,[5,50,95]).round(1), "depth max", tot_s.max())
# local thickness variability under a 20 mm probe footprint (for aberration): std of thickness among surface points within 10 mm
from scipy.spatial import cKDTree
tr = cKDTree(pts[:5000]); sub = pts[:5000]; tsub = th[:5000]
sds = [np.std(tsub[tr.query_ball_point(sub[i], 10)]) for i in range(0,5000,10)]
print("thickness SD within 20 mm footprint: median", np.median(sds).round(2), "pct90", np.percentile(sds,90).round(2))
np.save("ernie_footprint_sd.npy", np.array(sds))
