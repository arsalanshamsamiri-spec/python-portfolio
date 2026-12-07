"""No simulation: skull geometry under the 48.6 mm aperture in each 3D box.
Outer bone surface depth map -> tilt in-plane (along the 2D slice, 'lateral') and out-of-plane ('up'),
and the bone thickness variation along each direction."""
import importlib.util, json
from pathlib import Path
import numpy as np
from scipy import ndimage
TD = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("r", TD / "run3d.py"); r = importlib.util.module_from_spec(s); s.loader.exec_module(r)
out = {}
for z, a in [(125, 0), (125, 25), (140, 0), (140, 25), (155, 0), (155, 25)]:
    g = r.get_box(z, a); dx = r.DX * 1e3
    lo, hi = r.EIDX[0], r.EIDX[-1] + 1
    isb = np.isin(g[r.ARRAY_IDX:, lo:hi, lo:hi], r.BONE)
    has = isb.any(0)
    outer = np.where(has, np.argmax(isb, 0) * dx, np.nan)
    sm = ndimage.gaussian_filter(np.nan_to_num(outer, nan=np.nanmean(outer)), 2)
    gl, gu = np.gradient(sm, dx)
    tl, tu = np.degrees(np.arctan(np.abs(gl))), np.degrees(np.arctan(np.abs(gu)))
    tc = np.load(r.CACHE / f"z{z:03d}_a{a:+03d}_columns.npy") if (r.CACHE / f"z{z:03d}_a{a:+03d}_columns.npy").exists() else r.true_columns(g)
    eq = tc[..., 3]
    out[f"z{z:03d}_a{a:+03d}"] = d = dict(
        tilt_inplane_deg_median=float(np.median(tl)), tilt_outofplane_deg_median=float(np.median(tu)),
        tilt_inplane_deg_p90=float(np.percentile(tl, 90)), tilt_outofplane_deg_p90=float(np.percentile(tu, 90)),
        thick_sd_along_inplane_mm=float(eq.std(0).mean()), thick_sd_along_outofplane_mm=float(eq.std(1).mean()),
        equiv_bone_mean_mm=float(eq.mean()), equiv_bone_central_row_mm=float(eq[:, 13].mean()),
        outer_depth_range_mm=float(np.nanmax(outer) - np.nanmin(outer)))
    print(f"z{z} a{a}: " + ", ".join(f"{k} {v:.1f}" for k, v in d.items()))
(TD / "geometry.json").write_text(json.dumps(out, indent=1))
