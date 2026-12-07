import numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
lab = np.asarray(nib.as_closest_canonical(nib.load("m2m_ernie/final_tissues.nii.gz")).dataobj).squeeze().astype(int)
layers = [("1. Scalp (skin and soft tissue)", [5, 6, 9, 10, 7, 8, 4, 3, 2, 1], (1.0, 0.65, 0.52)),
          ("2. Skull (compact + spongy bone)", [7, 8, 4, 3, 2, 1], (1.0, 0.93, 0.70)),
          ("3. CSF (fluid around the brain)", [3, 2, 1], (0.41, 0.64, 1.0)),
          ("4. Gray matter (cortex: EEG source)", [2, 1], (0.62, 0.62, 0.62)),
          ("5. White matter (wiring underneath)", [1], (0.90, 0.90, 0.90))]


def shade(mask, axis, flip):
    m = np.flip(mask, axis) if flip else mask
    hit = m.any(axis)
    depth = np.argmax(m, axis).astype(float)
    depth = np.where(hit, depth, depth[hit].max())
    depth = ndimage.gaussian_filter(depth, 1.0)
    gy, gx = np.gradient(depth)
    n = np.dstack([-gx, -gy, np.ones_like(depth)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.5, 0.5, 0.7]); L /= np.linalg.norm(L)
    lam = np.clip(n @ L, 0, 1)
    dim = 1 - 0.5 * (depth - depth[hit].min()) / (np.ptp(depth[hit]) + 1e-9)
    return hit, 0.25 + 0.75 * lam * dim


# canonical RAS: axis0 left->right, axis1 back->front, axis2 bottom->top
views = [("left side", 0, False), ("top", 2, True), ("back", 1, False)]
fig, axs = plt.subplots(len(layers), 3, figsize=(10.5, 17))
for r, (name, labels, col) in enumerate(layers):
    mask = np.isin(lab, labels)
    for c, (vname, ax_, flip) in enumerate(views):
        hit, s = shade(mask, ax_, flip)
        img = np.ones(hit.shape + (3,))
        img[hit] = s[hit, None] * np.array(col)
        axs[r, c].imshow(np.rot90(img)); axs[r, c].axis("off")
        if r == 0:
            axs[r, c].set_title(f"view from the {vname}", fontsize=11)
    axs[r, 0].text(-0.05, 0.5, name, transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=11)
fig.suptitle("Ernie, peeled one layer at a time (SimNIBS example head, 1 mm voxels)", fontsize=13)
fig.tight_layout(rect=(0.03, 0, 1, 0.98))
fig.savefig("ernie/ernie_3d_layers.png", dpi=130)
print("ok")
