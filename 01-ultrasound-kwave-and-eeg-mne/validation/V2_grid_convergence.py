"""V2: grid-convergence check for the Day 11 300 kHz Oz run (13_cortex_fields_3d.py).
Re-runs the same 3D set-up (same box in mm, same array in mm) at several voxel sizes and
compares grid-independent quantities: skull transmission (TR focus |P| / water-beam peak),
focus size, focus position, and the phase coherence of P over the active cortex patch
(how much the AE sum cancels). Usage: python V2_grid_convergence.py 0.625,0.375"""
import sys, time, importlib.util, json
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("d11", HERE / "13_cortex_fields_3d.py")
d11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d11)

def configure(dx_mm):
    d11.DX = dx_mm * 1e-3; d11.vox = dx_mm
    d11.NA = int(round(70 / dx_mm)); d11.NL = int(round(62 / dx_mm)); d11.ARRAY_IDX = int(round(4 / dx_mm))
    d11.PML = max(10, int(round(5 / dx_mm)))
    d11.OUT = HERE / "focus3d_conv"

def metrics(f):
    z = np.load(f); P = z["P"]; g = z["label"]; tgt = tuple(z["target"]); w = z["water_pmax"]; vox = float(z["vox"])
    A = np.abs(P)
    pk = np.unravel_index(np.argmax(np.where(g > 0, A, 0) * (np.indices(A.shape)[0] > z["skull_end"]), axis=None), A.shape)
    trans = A[tgt] / w[(np.indices(w.shape)[0] > d11.ARRAY_IDX + 5)].max() if False else A[tgt] / np.max(w[d11.ARRAY_IDX + 10:])
    half = A >= 0.5 * A[pk]
    lab, _ = ndimage.label(half); blob = lab == lab[pk]
    ext = [(np.ptp(np.nonzero(blob)[i]) + 1) * vox for i in range(3)]
    # phase coherence over a 5 mm-sigma grey-matter patch around the target
    I = np.indices(A.shape).astype(np.float32)
    r2 = sum(((I[i] - tgt[i]) * vox) ** 2 for i in range(3))
    wgt = np.exp(-r2 / (2 * 5.0 ** 2)) * (g == 2)
    coh = np.abs((wgt * P).sum()) / (wgt * A).sum()
    return dict(dx_mm=vox, transmission=float(trans), focus_beam_mm=ext[0], focus_lr_mm=ext[1], focus_ud_mm=ext[2],
                peak_to_target_mm=float(np.linalg.norm((np.array(pk) - np.array(tgt)) * vox)), gm_phase_coherence=float(coh))

if __name__ == "__main__":
    dxs = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.625,0.375").split(",")]
    lab = d11.day6.load_ernie(HERE / "m2m_ernie")
    rows = []
    for dx in dxs:
        configure(dx)
        g = d11.cut_box(lab); tgt = d11.oz_target(g)
        print(f"dx {dx} mm: grid {d11.NA}x{d11.NL}x{d11.NL}, target {tgt}", flush=True)
        t0 = time.time()
        name = f"conv_dx{int(dx*1000):04d}_f300"
        d11.make_run(name, 300e3, g, tgt)
        f = d11.OUT / f"day11_{name}.npz"
        z = dict(np.load(f)); 
        sk = np.nonzero(np.isin(g[:, d11.NL // 2, d11.NL // 2], (4, 7, 8)))[0]
        z["skull_end"] = int(sk.max()) if len(sk) else 0; z["vox"] = dx
        np.savez_compressed(f, **z)
        m = metrics(f); m["minutes"] = (time.time() - t0) / 60; rows.append(m)
        print(json.dumps(m), flush=True)
        with open(HERE / "results" / "V2_grid_convergence.json", "w") as fh: json.dump(rows, fh, indent=1)
