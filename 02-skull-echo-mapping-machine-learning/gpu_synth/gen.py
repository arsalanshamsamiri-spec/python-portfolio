"""GPU synthetic training data: ./run.sh gpu_synth/gen.py <seed> <deadline HH:MM> [B]
One file per skull: synth_shared/gpu_synth/s<seed>_<k>_<b>.npz: kind, g (256,256 uint8), echo_pw1200 / echo_bb0 (64,856 float16,
GPU water reference subtracted, sampled every 2 DT = 64 ns, i.e. k-Wave echo[:, ::2]), H + oracle only if DO_H=1,
params (5, 64): d_water, d_soft, d_peq, d_diploe, d_equiv (mm)."""
import sys, time, datetime
sys.path.insert(0, "gpu_synth"); sys.path.insert(0, "skull_model")
from common import *
import torch, gtools as G, skulls
from core import elem_params
SUB_E, SUB_T = 1, 1          # sub-stepping is unstable with bone absorption (NaN), so k-Wave steps
DO_H = int(os.environ.get("DO_H", 0))   # TR transfer costs 2x the two echoes: off by default (params labels are free)
OUT = HERE / "synth_shared/gpu_synth"; OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
PK = ["d_water", "d_soft", "d_peq", "d_diploe", "d_equiv"]


def water(E, kind):
    p = HERE / f"gpu_synth/water_{kind}_sub{SUB_E}.npy"
    if p.exists(): return np.load(p)
    w = medium(np.zeros((NXC, NY), np.uint8))
    r = E.raw_nograd(*[T([x]) for x in w], kind).cpu().numpy()[0]; np.save(p, r); return r


def make_shard(gs, E, W):
    out = {}
    ms = [medium(g) for g in gs]
    for kind in ("pw1200", "bb0"):
        r = E.raw_nograd(*[T([x[j][:NXC] for x in ms]) for j in range(3)], kind).cpu().numpy()
        out[f"echo_{kind}"] = (r - W[kind][None])[:, :, ::2].astype(np.float16)
    if DO_H:
        Hs = []
        for k in range(0, len(ms), 4):
            Hs.append(G.transfer(*[T([x[j] for x in ms[k:k + 4]]) for j in range(3)], sub=SUB_T))
        out["H"] = np.concatenate(Hs).astype(np.complex64)
    out["params"] = np.stack([np.stack([elem_params(g)[k] for k in PK]) for g in gs]).astype(np.float32)
    out["g"] = np.stack(gs).astype(np.uint8)
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1]); hh, mm = map(int, sys.argv[2].split(":")); B = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    now = datetime.datetime.now(); dl = now.replace(hour=hh, minute=mm, second=0)
    if dl < now: dl += datetime.timedelta(days=1)
    E = G.Echo(sub=SUB_E); W = {k: water(E, k) for k in ("pw1200", "bb0")}
    k = 0
    while datetime.datetime.now() < dl:
        f0 = OUT / f"s{seed}_{k:04d}_0.npz"
        if f0.exists(): k += 1; continue
        t0 = time.time()
        rng = np.random.default_rng([seed, k])
        kinds, gs = zip(*[skulls.sample(rng) for _ in range(B)])
        d = make_shard(list(gs), E, W)
        for b in range(B):
            f = OUT / f"s{seed}_{k:04d}_{b}.npz"
            one = dict(g=d["g"][b], echo_pw1200=d["echo_pw1200"][b], echo_bb0=d["echo_bb0"][b], params=d["params"][b], kind=np.array(kinds[b]))
            if "H" in d: one["H"] = d["H"][b]; one["oracle"] = -np.angle(d["H"][b])
            np.savez_compressed(f.with_suffix(".tmp.npz"), **one); f.with_suffix(".tmp.npz").replace(f)
        print(f"s{seed}_{k:04d} {time.time() - t0:.0f}s {kinds}", flush=True); k += 1
