"""skull_model.model -- the 500 kHz focusing medium from per-element skull parameters (Day 15, skull_model folder).

    import sys; sys.path.insert(0, "skull_model")
    from model import build_medium, params_from_truth
    c, rho, alpha = build_medium(params)            # 256 x 256 focusing grid (DX 0.3 mm, array at row 10)
    phases = common.tr_phases_medium(c, rho, alpha)  # 1 sim

params: dict of 64-vectors (one per array element, order of m.ELEM_COLS), mm, measured STRAIGHT DOWN from the element face.
  d_water   element face -> skin                                                   required
  d_soft    skin -> outer bone surface (scalp)                                     required
and the bone, in ONE of these forms (first one present wins):
  d_peq     phase-equivalent compact thickness  = sum_dx (1/c - 1/1530) / (1/2800 - 1/1530)   (best; = truth "d_peq")
  d_equiv + d_diploe
            d_equiv  = Day 13 travel-time-equivalent thickness = 2800 * (one-way time through the bone)   (truth[:, 3])
            d_diploe = total thickness of the diploe (spongy, 2300 m/s) inside the bone under the element
            -> d_peq = d_equiv - 0.479 * d_diploe       (exact for compact|diploe|compact along a vertical ray)
  d_equiv + d_span  (d_span = geometric outer->inner surface distance)
            -> d_peq = (d_equiv/2800 - d_span/1530) / (1/2800 - 1/1530)
  d_equiv alone  -> Day 13 model (d_peq := d_equiv). This is what pulse-echo TIME alone gives, and it is biased by
            +0.48 mm per mm of diploe: the main reason the Day 13 model lost to the CT model.
The model: water 1500 | soft 1610 | compact bone 2800 of thickness d_peq | brain 1530 (Day 13 ASSUMED properties),
per vertical column, linear interpolation between elements, flat (edge value) beyond the array edges.
params_from_truth(g) gives the oracle values (all keys) for a label slice.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from core import column_medium, interp_cols, elem_params, DIP_K, CBR_

CB = 2800.0


def bone_peq(p):
    if "d_peq" in p: return np.asarray(p["d_peq"], float)
    eq = np.asarray(p["d_equiv"], float)
    if "d_diploe" in p: return eq - DIP_K * np.asarray(p["d_diploe"], float)
    if "d_span" in p: return (eq / CB - np.asarray(p["d_span"], float) / CBR_) / (1 / CB - 1 / CBR_)
    return eq


def build_medium(params, extrap="flat"):
    """-> (c, rho, alpha) 256 x 256"""
    d0 = interp_cols(np.asarray(params["d_water"], float), extrap)
    d1 = interp_cols(np.asarray(params["d_soft"], float), extrap)
    d2 = interp_cols(np.clip(bone_peq(params), 0, None), extrap)
    return column_medium(d0, d0 + d1, d0 + d1 + d2)


def params_from_truth(g):
    """oracle parameters of a 256-row label slice: d_water, d_soft, d_bone, d_equiv, d_outer, d_diploe, d_span, d_peq"""
    return elem_params(g)


if __name__ == "__main__":       # self-check: d_equiv+d_diploe reproduces d_peq on a single-run skull
    from common import get_slice
    p = params_from_truth(get_slice(140, 25)); print(np.abs(bone_peq({k: p[k] for k in ("d_equiv", "d_diploe")}) - p["d_peq"]).max())
