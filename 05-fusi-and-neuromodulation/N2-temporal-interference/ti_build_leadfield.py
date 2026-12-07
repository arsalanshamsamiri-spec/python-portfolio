"""N2 step 1: finite-difference volume conductor of SimNIBS 'ernie' and per-electrode lead fields.

Method: 7-point FD (finite-volume) Laplace solver div(sigma grad V) = -I on a 2 mm grid
(1 mm ernie labels downsampled by block mode, skull continuity checked). Each helmet EEG
electrode injects +1 mA over a ~5 mm radius scalp patch, reference electrode Cz returns it.
Any pair field is a difference of columns (superposition). Solved with CG + pyamg
smoothed-aggregation preconditioner.
Conductivities (S/m, SimNIBS 4 defaults; Thielscher 2011, Wagner 2004):
WM 0.126, GM 0.275, CSF 1.654, bone 0.010, scalp 0.465, eyes 0.5.
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, nibabel as nib, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg
from scipy import ndimage as ndi

M2M = "/home/user/ernie/m2m_ernie"
OUT = "/home/user/work/N2-temporal-interference/data"
os.makedirs(OUT, exist_ok=True)
H = 2  # mm
SIG = {"default": {1: 0.126, 2: 0.275, 3: 1.654, 4: 0.010, 5: 0.465, 6: 0.5}}
skull_s = float(sys.argv[1]) if len(sys.argv) > 1 else 0.010
tag = "" if len(sys.argv) <= 1 else f"_skull{skull_s:g}"
sig = dict(SIG["default"]); sig[4] = skull_s

img = nib.as_closest_canonical(nib.load(f"{M2M}/final_tissues.nii.gz"))
lab1 = np.asarray(img.dataobj)[..., 0].astype(np.uint8)
A1 = img.affine
# --- downsample to 2 mm by block mode, bone wins if >=3/8 (keeps thin skull continuous)
nx, ny, nz = (np.array(lab1.shape) // H)
b = lab1[:nx*H, :ny*H, :nz*H].reshape(nx, H, ny, H, nz, H).transpose(0, 2, 4, 1, 3, 5).reshape(nx, ny, nz, H**3)
counts = np.stack([(b == k).sum(-1) for k in range(7)], -1)
lab = counts.argmax(-1).astype(np.uint8)
lab[(counts[..., 4] >= 3) & (lab != 0)] = 4
lab[(counts[..., 4] >= 3) & (lab == 0) & (counts[..., 4] >= 4)] = 4
A2 = A1.copy(); A2[:3, :3] *= H
A2[:3, 3] = A1[:3, 3] + 0.5 * (H - 1) * np.diag(A1)[:3]  # centre of block
# leak check: intracranial (1,2,3) voxel 6-adjacent to scalp/air
intra = np.isin(lab, [1, 2, 3]); outer = np.isin(lab, [0, 5])
leak = intra & ndi.binary_dilation(outer, ndi.generate_binary_structure(3, 1))
print("leak voxels before fix:", leak.sum())
for _ in range(5):  # close skull holes from downsampling with bone (thin charm skull)
    lab[leak] = 4
    intra = np.isin(lab, [1, 2, 3]); leak = intra & ndi.binary_dilation(np.isin(lab, [0, 5]), ndi.generate_binary_structure(3, 1))
print("leak voxels after fix:", leak.sum())

sigma = np.zeros(lab.shape, np.float64)
for k, v in sig.items(): sigma[lab == k] = v
cond = sigma > 0
# keep largest connected component
cc, n = ndi.label(cond); sizes = np.bincount(cc.ravel()); sizes[0] = 0
cond = cc == sizes.argmax(); sigma[~cond] = 0
idx = -np.ones(lab.shape, np.int64); N = cond.sum(); idx[cond] = np.arange(N)
print("unknowns", N, "grid", lab.shape)
h = H * 1e-3
rows, cols, vals = [], [], []
diag = np.zeros(N)
for ax in range(3):
    sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3
    sl_a[ax] = slice(0, -1); sl_b[ax] = slice(1, None)
    sa, sb = sigma[tuple(sl_a)], sigma[tuple(sl_b)]
    m = (sa > 0) & (sb > 0)
    g = (2 * sa * sb / (sa + sb + 1e-30))[m] * h  # face conductance sigma*h^2/h
    ia, ib = idx[tuple(sl_a)][m], idx[tuple(sl_b)][m]
    rows += [ia, ib]; cols += [ib, ia]; vals += [-g, -g]
    np.add.at(diag, ia, g); np.add.at(diag, ib, g)
rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
# electrode positions (ernie subject space) for 64 helmet names
names64 = [l.split(",")[0] for l in open("/mnt/project-files/science-fair/3d-model/SONIC-EEG-Ablate-v3.1/electrode_positions_10-05.csv").read().split("\n")[1:] if l]
pos = {}
for l in open(f"{M2M}/eeg_positions/EEG10-10_UI_Jurak_2007.csv"):
    p = l.strip().split(",")
    if len(p) >= 5: pos[p[4]] = np.array(list(map(float, p[1:4])))
names = [n for n in names64 if n in pos]
PATCH_R = 5.0
if os.environ.get("V4"):
    # v4 CAD: 16 TI pads (20 mm). CAD frame -> ernie by least-squares affine fit on the 64 shared 10-05 names
    import json
    cad = {}
    for l in open("/mnt/project-files/science-fair/3d-model/SONIC-EEG-Ablate-v3.1/electrode_positions_10-05.csv").read().split("\n")[1:]:
        if l: p = l.split(","); cad[p[0]] = np.array(list(map(float, p[1:4])))
    X = np.array([np.r_[cad[n], 1] for n in names]); Y = np.array([pos[n] for n in names])
    T, *_ = np.linalg.lstsq(X, Y, rcond=None)
    print("CAD->ernie fit RMS mm", np.sqrt(((X @ T - Y) ** 2).sum(1).mean()))
    v4 = json.load(open("/mnt/project-files/science-fair/3d-model/SONIC-EEG-v4/parts_meta.json"))["v4"]["ti_electrodes"]
    names = [e["site"] for e in v4]
    for e in v4: pos[e["site"]] = np.r_[e["x"], e["y"], e["z"], 1] @ T
    PATCH_R = 10.0; tag = "_v4"; ref_name = names[0]
    extra = [x for x in os.environ.get("V4_EXTRA", "").split(",") if x]
    if extra: names = names + extra; tag = "_v4plus"  # candidate added pads at 10-10 sites
print(len(names), "electrodes")
# scalp surface voxels: scalp adjacent to air
air = lab == 0
surf = (lab == 5) & ndi.binary_dilation(air, ndi.generate_binary_structure(3, 1)) & cond
sv = np.argwhere(surf); sw = sv @ A2[:3, :3].T + A2[:3, 3]
patches = []
for nme in names:
    d = np.linalg.norm(sw - pos[nme], axis=1)
    near = sw[d.argmin()]
    sel = np.linalg.norm(sw - near, axis=1) <= PATCH_R
    patches.append(idx[tuple(sv[sel].T)])
ref = names.index("Cz") if not os.environ.get("V4") else 0
# ground: tiny conductance to ground at one deep scalp node of reference patch (keeps SPD)
diag_g = diag.copy(); diag_g[patches[ref][0]] += 1e-6
A = sp.csr_matrix((np.concatenate([vals, diag_g]), (np.concatenate([rows, np.arange(N)]), np.concatenate([cols, np.arange(N)]))), shape=(N, N))
t = time.time(); ml = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric", max_coarse=500)
M = ml.aspreconditioner(cycle="V"); print("amg setup", time.time() - t)
brain = np.isin(lab, [1, 2]) & cond
bidx = np.argwhere(brain)
E = np.zeros((len(names), len(bidx), 3), np.float32)
I = 1e-3
def grad_field(V):
    """E in each voxel from face current densities (normal J continuous across interfaces),
    E = J_voxel / sigma_voxel. Avoids the central-difference artefact across a skull boundary."""
    phi = np.zeros(lab.shape); phi[cond] = V
    J = np.zeros(lab.shape + (3,))
    for ax in range(3):
        s = np.moveaxis(sigma, ax, 0); f = np.moveaxis(phi, ax, 0)
        sf = 2 * s[1:] * s[:-1] / (s[1:] + s[:-1] + 1e-30)
        jf = -sf * (f[1:] - f[:-1]) / h          # face current density (A/m^2)
        ok = (s[1:] > 0) & (s[:-1] > 0)
        num = np.zeros(s.shape); cnt = np.zeros(s.shape)
        num[:-1] += np.where(ok, jf, 0); cnt[:-1] += ok
        num[1:] += np.where(ok, jf, 0); cnt[1:] += ok
        J[..., ax] = np.moveaxis(num / np.maximum(cnt, 1), 0, ax)
    return J / np.where(sigma > 0, sigma, 1)[..., None]
for k, nme in enumerate(names):
    if k == ref: continue
    rhs = np.zeros(N); rhs[patches[k]] += I / len(patches[k]); rhs[patches[ref]] -= I / len(patches[ref])
    t = time.time()
    x, info = spla.cg(A, rhs, M=M, rtol=1e-9, maxiter=500)
    Ef = grad_field(x)
    E[k] = Ef[brain]
    print(nme, info, f"{time.time()-t:.1f}s", "max|E| brain", np.linalg.norm(E[k], axis=1).max(), flush=True)
np.savez_compressed(f"{OUT}/leadfield{tag}.npz", E=E, bidx=bidx, names=np.array(names), ref=ref,
                    lab=lab, affine=A2, epos=np.array([pos[n] for n in names]))
print("saved")
