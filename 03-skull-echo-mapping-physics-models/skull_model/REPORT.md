# skull_model: why the Day 13 layered skull loses to the CT skull, and the cheapest model that doesn't (DRAFT 21:05)

**Status: experiments running; numbers below are preliminary (4-5 validation cases). Interface is fixed.**

## Main finding so far
The Day 13 "travel-time-equivalent" bone thickness `d_equiv = 2800 * (time through bone)` is the wrong quantity for focusing.
The model puts brain (1530 m/s) right below the model bone, so what has to match is the time to a FIXED depth, not the
time through the bone. The correct one-layer thickness is the **phase-equivalent thickness**

    d_peq = sum_dx (1/c - 1/1530) / (1/2800 - 1/1530)          (per element, along the vertical column)

For compact bone both agree. For diploe (2300 m/s) Day 13 makes the bone 1.22x thicker than the diploe, but the right answer
is 0.74x: `d_peq = d_equiv - 0.479 * d_diploe`. 3 mm of diploe -> 1.4 mm thickness error -> ~75 deg of phase.
The occipital test slices have up to 18 % diploe, which varies from element to element, so the Day 13 model with
PERFECT `d_equiv` has 0.5-0.9 mm (std across elements) of this error on the straight slices: above the 0.5 mm tolerance.
In the frontal validation slices the same error comes from sinuses (non-bone gaps inside the bone): the Day 13 truth
stops at the first gap.

Interim ladder, 13 selection cases (9 validation ernie + 2 diploe-rich trainable ernie + 2 thick procedural), oracle parameters,
mostly ray-screened: naive 30.2 | Day 13 (d_equiv) 39.9 | true thickness all 2800 m/s 41.3 | time + diploe 41.9 |
phase-equivalent d_peq 42.8 | true per-column geometry (all 256 columns) 42.6 | CT surfaces with assumed speeds 44.5 | CT 45.1 | oracle 45.9.
Soft-tissue speed: every soft pixel between skin and bone in ernie is scalp (label 5, 1610 m/s = the assumed value), so
this factor is exactly zero here. Brain 1530 vs 1546: no measurable effect (ray screen 45.2 vs 45.1).

## Interface for estimators: `skull_model/model.py`
`build_medium(params)` -> `(c, rho, alpha)` on the 256 x 256 grid. `params` = dict of 64-vectors in mm, measured straight
down from each element:

| key | meaning | status |
|---|---|---|
| `d_water` | face -> skin | required |
| `d_soft` | skin -> outer bone surface | required |
| `d_peq` | phase-equivalent compact thickness (formula above) | bone option 1 (best) |
| `d_equiv` + `d_diploe` | Day 13 time-equivalent thickness + total diploe thickness; model uses d_equiv - 0.479 d_diploe | bone option 2 (measurable: time of the inner echo + diploe echoes) |
| `d_equiv` + `d_span` | time-equivalent + geometric outer->inner distance; exact also with sinuses, but span errors count 2.2x | bone option 3 |
| `d_equiv` alone | Day 13 behaviour | fallback |

`params_from_truth(g)` returns the oracle values for any label slice (`core.elem_params`), so new training targets
(`d_peq`, `d_diploe`, `d_span`) can be computed from the `g` stored in every `data/*.npz`.

## Method (cheap evaluation)
1. Reciprocity: the TR recording through the TRUE slice gives the complex transfer H_k (element -> target). For any phases,
   at_target = K |sum_k H_k e^{i phi_k}|. Checked on z160_a+160: naive real 27.8 / predicted 27.5; CT real 45.3 / predicted 45.4.
   K depends only on the tissue at the target pixel (0.1083 for grey/white matter).
2. Ray screen (0 sims): phases(variant) ~ oracle TR phases + straight-ray phases(variant) - straight-ray phases(truth).
   Matches the TR sims within ~1 point (Day 13 layered: ray 24.6 vs sim 25.3; 42.2 vs 42.2). Used to screen variants and for
   the noise tolerance; the important variants are confirmed with real TR sims.
