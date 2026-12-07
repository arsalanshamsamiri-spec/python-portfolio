"""Focus with thick_net estimates (run from echo_lab: ./run.sh thick_net/focus.py val|test [method] [weights-glob]).
Estimates (d_water, d_soft, d_peq) -> skull_model.build_medium -> TR phases on the GPU (fwi/tr.py, 0 CPU sims).
val : scores by reciprocity on the GPU (fwi/evalgpu.py), 0 CPU sims.
test: additionally fires into the true slice with common.evaluate (1 CPU sim per slice). Resumable jsonl output."""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB / "fwi"))
import common
import evalgpu as EG, tr, torch


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(s)
    sys.modules[name] = mod; s.loader.exec_module(mod); return mod


sys.path.insert(0, str(HERE))
import prep
TN = _load("thicknet_model", HERE / "model.py")
SMM = _load("skullmodel_model", LAB / "skull_model" / "model.py")
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")


def gpu_phases(est_list, keys=("d_water", "d_soft", "d_peq")):
    """list of (64,K) estimates -> TR phases through the skull_model medium (GPU)"""
    out = []
    for k in range(0, len(est_list), 4):
        ms = [SMM.build_medium({kk: e[:, j] for j, kk in enumerate(keys)}) for e in est_list[k:k + 4]]
        H = tr.transfer(T([x[0] for x in ms]), T([x[1] for x in ms]), T([x[2] for x in ms]))
        out += list(-np.angle(H))
    return out


def cases(which):
    if which == "test":
        return [(common.slice_name(z, a), (z, a), {k: common.test_echoes(z, a, k) for k in prep.PINGS}) for z, a in common.TEST]
    out = []
    for i in json.load(open(HERE / "val_ernie.json")):
        try: d = common.load(i)
        except Exception: continue
        z, a = map(int, i[1:].split("_")); out.append((i, (z, a), {k: d[f"echo_{k}"] for k in prep.PINGS}))
    return out


if __name__ == "__main__":
    which = sys.argv[1]; method = sys.argv[2] if len(sys.argv) > 2 else "thicknet"
    pattern = sys.argv[3] if len(sys.argv) > 3 else "*.pt"
    nets = TN.load_ensemble(pattern)
    C = cases(which)
    names = [c[0] for c in C]
    est = [TN.predict(c[2], nets) for c in C]
    truth = [prep.rich_layers(common.get_slice(*c[1])) for c in C]
    ph = gpu_phases(est)
    ph_true = gpu_phases(truth)               # layered model with PERFECT d_peq (reference ceiling)
    H = EG.H_true([(n, c[1]) for n, c in zip(names, C)])
    naive = common.m.naive_phases()
    rows = []
    for k, n in enumerate(names):
        r = dict(slice=n, method=method, gpu_pct=round(float(EG.at_target_pct(H[k], ph[k])), 2),
                 gpu_naive=round(float(EG.at_target_pct(H[k], naive)), 2),
                 gpu_layered_true=round(float(EG.at_target_pct(H[k], ph_true[k])), 2),
                 thickness_mae_mm=round(float(np.abs(est[k][:, 2] - truth[k][:, 2]).mean()), 3),
                 d_equiv_mae_mm=round(float(np.abs(est[k][:, 3] - truth[k][:, 3]).mean()), 3),
                 d0_mae_mm=round(float(np.abs(est[k][:, 0] - truth[k][:, 0]).mean()), 3),
                 d1_mae_mm=round(float(np.abs(est[k][:, 1] - truth[k][:, 1]).mean()), 3),
                 phases=ph[k].tolist(), est=est[k].tolist())
        rows.append(r)
    keys = ["gpu_pct", "gpu_naive", "gpu_layered_true", "thickness_mae_mm", "d_equiv_mae_mm", "d0_mae_mm", "d1_mae_mm"]
    for r in rows: print(r["slice"], {k: r[k] for k in keys}, flush=True)
    print("MEAN", method, which, {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys},
          "beats naive", sum(r["gpu_pct"] > r["gpu_naive"] for r in rows), "/", len(rows), flush=True)
    out = HERE / f"focus_{which}_{method}.jsonl"
    if which == "test":
        done = {json.loads(l)["slice"]: json.loads(l) for l in open(out)} if out.exists() else {}
        for r in rows:
            if r["slice"] in done and np.allclose(done[r["slice"]]["phases"], r["phases"]): continue
            z, a = C[names.index(r["slice"])][1]
            st = common.evaluate(common.get_slice(z, a), np.array(r["phases"]))
            r.update({k: round(v, 3) for k, v in st.items()})
            with open(out, "a") as fh: fh.write(json.dumps(r) + "\n")
            print(r["slice"], st, flush=True)
    else:
        with open(out, "w") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
