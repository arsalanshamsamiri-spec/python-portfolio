"""Final stage.
  ./run.sh gpu_synth/final.py predict <ckpt_tag> [<ckpt_tag2> ...]   (GPU) val selection of the blend + test phases + reciprocity estimate
  ./run.sh gpu_synth/final.py sim <worker> <n_workers> <method> [...] (CPU k-Wave common.evaluate, TEST only)
  ./run.sh gpu_synth/final.py collect                                 -> results/gpu_synth_test.csv
"""
import sys, json
sys.path.insert(0, "gpu_synth")
from phases import *
import train as TRN

OUTP = GS / "test_phases.npz"; SIMD = GS / "sims"; SIMD.mkdir(exist_ok=True)
LAMS = np.round(np.arange(0, 1.01, 0.1), 2)


def net_of(tag):
    import torch
    sd = torch.load(GS / f"ck_{tag}.pt", map_location="mps")
    w = sd["enc.0.weight"].shape[0]
    net = TRN.Net(w).to("mps"); net.load_state_dict(sd); return net


def test_X():
    return np.stack([np.stack([test_echoes(z, a, "pw1200")[:, ::2], test_echoes(z, a, "bb0")[:, ::2]]) for z, a in TEST]).astype(np.float16)


def predict(tags):
    ids = data_ids("ernie_val")
    Dv = TRN.load_kwave(ids); Hv = np.stack([H_val(i) for i in ids])
    Xt = test_X(); Ht = np.stack([H_test(z, a) for z, a in TEST])
    out = {}; summ = {}
    Pv_all, Pt_all, PHv_all, PHt_all = [], [], [], []
    for tag in tags:
        net = net_of(tag)
        Pv, PHv = TRN.predict(net, Dv["X"]); Pt, PHt = TRN.predict(net, Xt)
        Pv_all.append(Pv); Pt_all.append(Pt); PHv_all.append(PHv); PHt_all.append(PHt)
    Pv = np.mean(Pv_all, 0); Pt = np.mean(Pt_all, 0)                               # ensemble of parameter predictions
    PHv = np.angle(np.mean(np.exp(1j * np.array(PHv_all)), 0)); PHt = np.angle(np.mean(np.exp(1j * np.array(PHt_all)), 0))
    print("val param MAE w/s/peq", np.abs(Pv - Dv["P"]).mean((0, 2))[:3].round(2), flush=True)
    phv = np.stack(model_phases(list(Pv))); pht = np.stack(model_phases(list(Pt)))
    cand = {"gs_model": (phv, pht), "gs_direct": (PHv, PHt)}
    for k, (a, b) in list(cand.items()):
        sc = [pct(Hv, blend(a, l)).mean() for l in LAMS]
        lam = float(LAMS[int(np.argmax(sc))]); summ[k] = dict(val=[round(float(x), 2) for x in sc], lam=lam)
        cand[k + "_safe"] = (blend(a, lam), blend(b, lam))
    summ["naive_val"] = float(pct(Hv, np.tile(NAIVE, (len(ids), 1))).mean())
    summ["oracle_val"] = float(pct(Hv, -np.angle(Hv)).mean())
    for k, (a, b) in cand.items():
        summ[k + "_valpct"] = float(pct(Hv, a).mean()); summ[k + "_val_per"] = [round(float(x), 1) for x in pct(Hv, a)]
        summ[k + "_test_recip"] = [round(float(x), 2) for x in pct(Ht, b)]
        for (z, an), p in zip(TEST, b): out[f"{k}__{slice_name(z, an)}"] = p
        for i, p in zip(ids, a): out[f"{k}__val__{i}"] = p
    summ["naive_test_recip"] = [round(float(x), 2) for x in pct(Ht, np.tile(NAIVE, (12, 1)))]
    summ["tags"] = tags; summ["Ptest"] = Pt.round(2).tolist()
    np.savez(OUTP, **out); json.dump(summ, open(GS / "final_summary.json", "w"), indent=1)
    for k in cand: print(k, "val", round(summ[k + "_valpct"], 2), "test(recip)", round(float(np.mean(summ[k + "_test_recip"])), 2))
    print("naive val", round(summ["naive_val"], 2), "test(recip)", round(float(np.mean(summ["naive_test_recip"])), 2), "| lams", {k: summ[k]["lam"] for k in ("gs_model", "gs_direct")})


def sim(w, n, methods):
    P = np.load(OUTP)
    for j, (z, a) in enumerate(TEST):
        if j % n != w: continue
        for meth in methods:
            f = SIMD / f"{meth}__{slice_name(z, a)}.json"
            if f.exists(): continue
            st = evaluate(get_slice(z, a), P[f"{meth}__{slice_name(z, a)}"])
            json.dump(st, open(f, "w")); print(meth, slice_name(z, a), st, flush=True)


def collect():
    import pandas as pd
    summ = json.load(open(GS / "final_summary.json"))
    rows = []
    for f in sorted(SIMD.glob("*.json")):
        meth, sl = f.stem.split("__"); st = json.load(open(f))
        j = [slice_name(*t) for t in TEST].index(sl)
        rows.append(dict(slice=sl, method=meth, at_target_pct=round(st["at_target_pct"], 2), peak_pct=round(st["peak_pct"], 2),
                         shift_mm=round(st["shift_mm"], 2), recip_est_pct=summ[meth + "_test_recip"][j]))
    out = RESULTS / "gpu_synth_test.csv"
    if out.exists(): out.unlink()
    write_rows("gpu_synth_test", rows)
    d = pd.DataFrame(rows); print(d.groupby("method")[["at_target_pct", "recip_est_pct"]].agg(["mean", "count"]))


def valscore(tags):
    """validation only (no test numbers): param route + direct head per checkpoint, and their blends with naive"""
    ids = data_ids("ernie_val"); Dv = TRN.load_kwave(ids); Hv = np.stack([H_val(i) for i in ids])
    nv = pct(Hv, np.tile(NAIVE, (len(ids), 1)))
    print("naive", nv.mean().round(2), "true-param model 48.33, oracle", pct(Hv, -np.angle(Hv)).mean().round(2))
    for tag in tags:
        net = net_of(tag); Pv, PHv = TRN.predict(net, Dv["X"])
        phv = np.stack(model_phases(list(Pv)))
        for nm, ph in (("model", phv), ("direct", PHv)):
            sc = [pct(Hv, blend(ph, l)).mean() for l in LAMS]
            per = pct(Hv, ph)
            print(tag, nm, "val", round(float(per.mean()), 2), "beats naive", int((per > nv).sum()), "/13 | blend curve", np.round(sc, 1).tolist(), flush=True)
        print(tag, "MAE w/s/peq", np.abs(Pv - Dv["P"]).mean((0, 2))[:3].round(2))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "valscore": valscore(sys.argv[2:]); sys.exit()
    if c == "predict": predict(sys.argv[2:])
    elif c == "sim": sim(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
    else: collect()
