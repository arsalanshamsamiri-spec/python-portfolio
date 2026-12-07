"""Procedural + augmented-ernie skull sampler for GPU synthetic data (256 x 256 label grids)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import *
from scipy import ndimage
import d14_dataset as D14, gen_data

VAL = val_ernie()


def ernie_pool():
    """trainable ernie slice files: angle >= 70 (away from the occiput), not a TEST slice, and not close to a VAL slice"""
    out = []
    for p in sorted(SLICES.glob("z*_a*.npy")):
        z = int(p.stem[1:4]); a = int(p.stem.split("_a")[1])
        if (z, a) in TEST or a < 70 or a > 290: continue
        if any(abs(z - zv) < 12 and abs(a - av) < 15 for zv, av in VAL): continue
        out.append((z, a))
    return out


def regap(g, gap_mm):
    half = int(round(64 * 0.75 / 2 / 0.3)); ap = g[:, NY // 2 - half: NY // 2 + half] > 0
    ap[:AR + 1] = False
    first = np.argmax(ap, 0)[ap.any(0)].min()
    sh = int(round(AR + gap_mm / 0.3)) - first
    if sh > 0: g = np.concatenate([np.zeros((sh, NY), np.uint8), g[:-sh]], 0)
    elif sh < 0: g = np.concatenate([g[-sh:], np.repeat(g[-1:], -sh, 0)], 0)
    g[:AR + 1] = 0
    return g


def aug_ernie(g, rng):
    g = g[:, ::-1] if rng.random() < 0.5 else g
    th = np.deg2rad(rng.uniform(-12, 12)); sz = rng.uniform(0.85, 1.2); dy = rng.uniform(-20, 20)
    piv = np.array([AR + 15.0, NY / 2])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1 / sz, 1.0])
    off = piv - R @ (piv + np.array([0, dy]))
    g = ndimage.affine_transform(np.ascontiguousarray(g), R, offset=off, order=0, mode="nearest").astype(np.uint8)
    return regap(g, rng.uniform(2.0, 9.0))


def ok(g):
    t = m.true_layers(g)
    return bool((t[:, 2] > 0.5).all() and ((t[:, 0] + t[:, 1] + t[:, 2]) < 42).all())


_POOL = None


def sample(rng, kind=None):
    """-> (kind, g256); kind in rand / thick / ernie (default: 30/30/40 %)"""
    global _POOL
    if kind is None:
        u = rng.random(); kind = "rand" if u < 0.3 else ("thick" if u < 0.6 else "ernie")
    for _ in range(200):
        if kind == "rand":
            g = extend(np.asarray(D14.random_skull(int(rng.integers(10000, 10 ** 8))), np.uint8)); k = "rand"
        elif kind == "thick":
            g = extend(np.asarray(gen_data.thick_skull(int(rng.integers(10000, 10 ** 8))), np.uint8)); k = "thick"
        else:
            if _POOL is None: _POOL = ernie_pool()
            z, a = _POOL[rng.integers(len(_POOL))]; g = aug_ernie(get_slice(z, a), rng); k = f"ernie{z}_{a}"
        if ok(g): return k, g
    raise RuntimeError("no valid skull")


if __name__ == "__main__":
    P = ernie_pool(); print(len(P), P)
    rng = np.random.default_rng(0); ks = [sample(rng)[0] for _ in range(40)]; print(ks)
