"""Extra training data on the GPU (fwi/ torch k-Wave clone, 0 CPU sims).
./run.sh phase_net/gpu_gen.py <kind> <n> <seed0>
kind: ernie  -> new ernie slices far from the occiput (|ang|>=70 deg), random z/angle, kept away from the val slices
      thick  -> gen_data.thick_skull(seed), seeds from 20000
      rand   -> d14_dataset.random_skull(seed), seeds from 30000
Saves phase_net/gdata/<id>.npz with g, truth, echo_pw1200, echo_bb0, oracle, H (complex 64)."""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import torch; torch.set_num_threads(1)
sys.path.insert(0, "fwi")
from common import *
import fwd, tr
import d14_dataset as D14

PN = Path(__file__).resolve().parent; GD = LAB_SHARED = (PN.parent / "synth_shared" / "phase_net"); GD.mkdir(parents=True, exist_ok=True); GS = PN / "gslices"; GS.mkdir(exist_ok=True)
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
kind, n, s0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
VAL = val_ernie()
E = fwd.Echo()


def wref(k):
    f = PN / f"gwater_{k}.npy"
    if f.exists(): return np.load(f)
    w = m.ASSUMED["water"]; sh = (1, NXC, NY)
    with torch.no_grad():
        r = E.raw(T(np.full(sh, w[0])), T(np.full(sh, w[1])), T(np.full(sh, w[2])), k)[0].cpu().numpy()
    np.save(f, r); return r


_E07 = {}


def cut(z, a):
    f = GS / f"z{z:03d}_a{a:+04d}.npy"
    if f.exists(): return np.load(f)
    if not _E07:
        s = importlib.util.spec_from_file_location("e07", ROOT / "07_ernie_skull_focus.py")
        e07 = importlib.util.module_from_spec(s); s.loader.exec_module(e07)
        _E07["m"] = e07; _E07["lab"] = e07.load_ernie(ROOT / "m2m_ernie")
    g = np.asarray(_E07["m"].cut_slice(_E07["lab"], z, float(a))[0], np.uint8); np.save(f, g); return g


def items():
    rng = np.random.default_rng(s0)
    out = []
    if kind == "ernie":
        tries = 0
        while len(out) < n and tries < 20 * n:
            tries += 1
            z = int(rng.integers(96, 178)); a = int(rng.integers(70, 291))
            if any(abs(z - zv) <= 6 and abs(a - av) <= 12 for zv, av in VAL): continue   # keep validation honest
            iid = f"ge{z}_{a}"
            if (GD / f"{iid}.npz").exists(): continue
            g = cut(z, a)
            if not usable(g): continue
            out.append((iid, g, g))
    else:
        for k in range(n):
            s = s0 + k; iid = f"g{kind[0]}{s}"
            if (GD / f"{iid}.npz").exists(): continue
            import gen_data
            g = (gen_data.thick_skull(s) if kind == "thick" else D14.random_skull(s)).astype(np.uint8)
            out.append((iid, g, extend(g)))
    return out


if __name__ == "__main__":
    wr = {k: wref(k) for k in ("pw1200", "bb0")}
    L = items(); print(len(L), "items", flush=True)
    B = 4
    for k in range(0, len(L), B):
        t0 = time.time(); ch = L[k:k + B]
        me = [medium(g[:NXC]) for _, g, _ in ch]; mf = [medium(G) for _, _, G in ch]
        ec = {}
        with torch.no_grad():
            for p in ("pw1200", "bb0"):
                ec[p] = E.raw(*[T([x[j] for x in me]) for j in range(3)], p).cpu().numpy()
            H = tr.transfer(*[T([x[j] for x in mf]) for j in range(3)])
        for b, (iid, g, G) in enumerate(ch):
            d = dict(g=g[:NXC], truth=m.true_layers(G), echo_pw1200=(ec["pw1200"][b] - wr["pw1200"]).astype(np.float32),
                     echo_bb0=(ec["bb0"][b] - wr["bb0"]).astype(np.float32), oracle=-np.angle(H[b]), H=H[b])
            np.savez_compressed(GD / f"{iid}.npz", **d)
        print(f"{[c[0] for c in ch]} {time.time()-t0:.0f}s", flush=True)
