"""Final held-out evaluation of the classic (non-learned) echo -> skull -> phase pipeline on common.TEST.
  classic_helm : migration picks -> layered skull (bone speed CB) -> 500 kHz Helmholtz phases (0 k-Wave sims)
  classic_TR   : same skull -> k-Wave time reversal (1 sim per slice), for comparison
Run: ./run.sh classic/run_test.py [helm|tr|val|fig]..."""
import sys, csv, time
sys.path.insert(0, "classic")
from migrate import *
from phasemodel import *

CB = 2700.0          # chosen on training/validation files only (see REPORT.md)
OUT = CH
steps = sys.argv[1:] or ["est", "helm", "tr", "val"]


def full_estimate(e, cb=CB):
    A = stage_a(e)
    r = deconv(e, Q["eps"])
    A["I2"] = image2(r, A["zo"], cb=cb / 1000)
    est, zb = stage_b(A)
    A["zb"] = zb
    return est, A


def run_est():
    res = {}
    for z, a in TEST:
        n = slice_name(z, a); t0 = time.time()
        e = test_echoes(z, a, "bb0")
        est, A = full_estimate(e)
        g = get_slice(z, a); tr = m.true_layers(g)
        res[f"{n}__d0"] = est[:, 0]; res[f"{n}__d1"] = est[:, 1]
        res[f"{n}__d2_geom"] = est[:, 2]; res[f"{n}__d2_equiv"] = est[:, 2] * 2800 / CB
        res[f"{n}__est64"] = np.column_stack([est[:, 0], est[:, 1], est[:, 2] * 2800 / CB])
        res[f"{n}__zo_cols_mm"] = A["zo"]; res[f"{n}__zbone_cols_mm"] = A["zb"]
        res[f"{n}__I1"] = A["I1"].astype(np.float16); res[f"{n}__I2"] = A["I2"].astype(np.float16)
        res[f"{n}__phases_helm"] = phases_est(est, CB, scale=False)
        res[f"{n}__truth"] = tr
        print(n, f"thickness MAE {np.abs(est[:, 2] * 2800 / CB - tr[:, 3]).mean():.2f} mm  ({time.time() - t0:.0f} s)", flush=True)
    res["cols_x_mm"] = XI; res["z1_mm"] = Z1; res["zb_mm"] = ZB; res["bone_speed_model"] = np.array(CB)
    np.savez_compressed(OUT / "test_estimates.npz", **res)


def load_est():
    return dict(np.load(OUT / "test_estimates.npz"))


def save_phases(d, fname="test_phases.npz"):
    f = OUT / fname
    old = dict(np.load(f)) if f.exists() else {}
    old.update(d); np.savez(f, **old)


def run_eval(method, part=None, fname="test_phases.npz"):
    R = load_est(); rows = []; ph_out = {}
    sl = TEST if part is None else TEST[part::2]
    for z, a in sl:
        n = slice_name(z, a); g = get_slice(z, a)
        est = np.column_stack([R[f"{n}__d0"], R[f"{n}__d1"], R[f"{n}__d2_geom"]])
        if method == "classic_helm":
            ph = R[f"{n}__phases_helm"]
        else:
            ph = m.tr_phases(*medium_est(est, CB, scale=False))
        st = evaluate(g, ph)
        ph_out[f"{method}__{n}"] = ph
        mae = float(np.abs(R[f"{n}__d2_equiv"] - R[f"{n}__truth"][:, 3]).mean())
        base = baseline_phases(z, a)
        row = dict(slice=n, method=method, at_target_pct=round(st["at_target_pct"], 2), peak_pct=round(st["peak_pct"], 2),
                   shift_mm=round(st["shift_mm"], 2), thickness_mae_mm=round(mae, 2),
                   phase_coh_vs_oracle=round(coh(ph, base["oracle"]), 3))
        rows.append(row); print(row, flush=True)
        save_phases(ph_out, fname)
        write_rows("classic_test", [row])


def run_val():
    """validation phases (Helmholtz) for later ensembling: classic_helm__val__<id>"""
    out = {}
    for i in data_ids("ernie_val"):
        d = load(i)
        est, _ = full_estimate(d["echo_bb0"])
        out[f"classic_helm__val__{i}"] = phases_est(est, CB, scale=False)
        print(i, "val coh", round(coh(out[f"classic_helm__val__{i}"], d["oracle"]), 3), "naive", round(coh(m.naive_phases(), d["oracle"]), 3), flush=True)
        save_phases(out, "val_phases.npz")


if __name__ == "__main__":
    if "est" in steps: run_est()
    if "helm" in steps: run_eval("classic_helm")
    if "tr" in steps: run_eval("classic_TR")
    if "tr0" in steps: run_eval("classic_TR", 0, "tr0_phases.npz")
    if "tr1" in steps: run_eval("classic_TR", 1, "tr1_phases.npz")
    if "val" in steps: run_val()
