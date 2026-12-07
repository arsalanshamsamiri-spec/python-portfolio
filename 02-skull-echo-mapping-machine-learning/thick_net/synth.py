"""(output: echo_lab/synth_shared/thick_net/; params = 64x4 [d_water, d_soft, d_peq, d_diploe] mm)
GPU-synthesised extra training skulls (fwi/fwd.Echo, 0 CPU k-Wave sims).
./run.sh thick_net/synth.py <start> <n>   -> thick_net/synth/s<seed>.npz with g, echo_pw1200, echo_bb0
seed < 6000: Day 14 random_skull(seed) ; seed >= 6000: gen_data.thick_skull(seed).  (Seeds don't overlap data/ ids.)
Water reference is simulated with the same GPU solver, so only the solver mismatch (corr ~0.995) separates these from k-Wave."""
import sys, time
from pathlib import Path
import numpy as np, torch
TNH = Path(__file__).resolve().parent
sys.path.insert(0, str(TNH.parent / "fwi"))
from common import *
import fwd, tr
torch.set_num_threads(1)
import d14_dataset as D14
from gen_data import thick_skull

WREF = TNH / "synth"; WREF.mkdir(exist_ok=True)
OUT = TNH.parent / "synth_shared" / "thick_net"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(TNH)); import prep
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
E = fwd.Echo()
B = 4


def raw(gs, kind):
    ms = [medium(np.asarray(g, np.uint8)) for g in gs]
    with torch.no_grad():
        r = E.raw(*[T([x[j] for x in ms]) for j in range(3)], kind)
    return r.cpu().numpy()


wref = {}
for k in ("pw1200", "bb0"):
    p = WREF / f"water_{k}.npy"
    if not p.exists():
        np.save(p, raw([np.zeros((NXC, NY), np.uint8)], k)[0])
    wref[k] = np.load(p)

start, n = int(sys.argv[1]), int(sys.argv[2])
seeds = [s for s in range(start, start + n) if not (OUT / f"s{s}.npz").exists()]
for i in range(0, len(seeds), B):
    t0 = time.time(); ch = seeds[i:i + B]
    gs = [np.asarray(thick_skull(s) if s >= 6000 else D14.random_skull(s), np.uint8)[:NXC] for s in ch]
    ech = {k: raw(gs, k) for k in ("pw1200", "bb0")}
    ms = [medium(extend(g)) for g in gs]
    H = tr.transfer(*[T([x[j] for x in ms]) for j in range(3)])
    for j, s in enumerate(ch):
        r = prep.rich_layers(gs[j])
        np.savez_compressed(OUT / f"s{s}.npz", g=gs[j], oracle=-np.angle(H[j]),
                            params=np.stack([r[:, 0], r[:, 1], r[:, 2], r[:, 4]], 1), params_keys=np.array(["d_water", "d_soft", "d_peq", "d_diploe"]),
                            **{f"echo_{k}": (ech[k][j] - wref[k]).astype(np.float32) for k in ech})
    print(ch, f"{time.time()-t0:.0f}s", flush=True)
