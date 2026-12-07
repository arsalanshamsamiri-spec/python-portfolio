# fwi: full-waveform inversion of the skull from the array echoes — NEGATIVE result

**Bottom line:** FWI recovered the outer skull surface (error 1.76 -> 0.99 mm) but not the bone thickness (equivalent-thickness
MAE 2.13 mm, worse than the 1.96 mm starting guess and Day 14's 1.2 mm). Focusing with the inverted skull is WORSE than naive
on validation (efficiency 0.59 vs 0.72). Stopped on validation evidence; **no TEST sims, no TEST numbers** (results/fwi_test.csv
not written). k-Wave sims used: 0. Figure: `fwi_summary.png`.

## Reusable tools (see GPU_TOOLS.md)
- `solver2.py`: differentiable PyTorch/MPS re-implementation of k-Wave kspaceFirstOrder2D (k-space PSTD, staggered grid, power-law
  absorption, k-Wave PML, additive source). Vs k-Wave echoes: corr 0.993-0.995 (bb0), 0.998-0.999 (pw1200), gain 1.00.
  (Packing two FP32 fields of very different size into one complex FFT blew up on MPS; fixed by rescaling.)
- `tr.py` / `evalgpu.py`: GPU time reversal (0-1.4 deg from k-Wave oracle phases on 3 of 4 slices; 14.7 deg on e148_160, focusing efficiency still 0.986) and focusing by reciprocity
  (efficiency = |sum H e^{i phi}| / sum|H|; at_target_pct = 0.10831 |sum H e^{i phi}| with skull_model's constant). 0 CPU sims.
- `fwdc.py`: coarse 0.6 mm echo model, ~10x faster, valid below ~0.7 MHz (corr ~0.94 vs k-Wave after an 80 ns static shift).

## Method
Skull = 3 smooth curves (12 knots over +-26 mm): skin depth, scalp thickness (1610 m/s), one bone layer (2800 m/s), brain below.
Start: envelope picks (calibrated on training skulls) + best of 5 global bone thicknesses. 20 Adam iterations on an envelope misfit,
then 25 on a gain-free L2 (correlation) misfit; bb0 ping low-passed to 0.7 MHz; coarse solver, all 10 slices in one GPU batch
(~60-90 s/iteration). TR through the inverted model on the GPU, focusing estimated by reciprocity on the TRUE slice.

## Validation (10 of 13 val_ernie slices; e172_145/205/250 had no data yet). Efficiency: 1 = oracle TR
| slice | naive | FWI | FWI start | true curves (ceiling) | outer err start->FWI (mm) | equiv-thickness MAE (mm) |
|---|---|---|---|---|---|---|
| z136_a+070 | 0.49 | 0.39 | 0.61 | 0.92 | 1.62->0.57 | 3.11 |
| z148_a+070 | 0.93 | 0.88 | 0.89 | 0.96 | 1.43->0.64 | 0.68 |
| z148_a+160 | 0.55 | 0.06 | 0.29 | 0.46 | 1.66->0.49 | 6.44 (sinus) |
| z148_a+250 | 0.60 | 0.47 | 0.14 | 0.97 | 2.75->2.80 | 1.62 |
| z160_a+070 | 0.93 | 0.93 | 0.74 | 0.95 | 0.94->0.31 | 0.55 |
| z160_a+115 | 0.80 | 0.47 | 0.72 | 0.89 | 2.83->1.33 | 1.75 |
| z160_a+160 | 0.58 | 0.55 | 0.45 | 0.44 | 1.57->0.36 | 2.48 |
| z160_a+205 | 0.58 | 0.37 | 0.55 | 0.88 | 3.03->2.67 | 3.30 |
| z160_a+265 | 0.92 | 0.81 | 0.88 | 0.89 | 0.88->0.37 | 0.72 |
| z172_a+100 | 0.84 | 0.94 | 0.94 | 0.96 | 0.92->0.30 | 0.66 |
| **mean** | **0.72** | **0.59** | 0.62 | **0.83** | **1.76->0.99** | **2.13** |

FWI beats naive on 1 of 10 slices (ties 1). FWI per-element estimates in the Day 13 layered model: 0.56.
The ceiling with the true curves is 0.83, so the parametrisation is not the bottleneck; the thickness estimate is.

## Why thickness failed
1. **Cycle skipping.** At truth the L2 misfit is 0.43-0.74, but 0.5 mm off in depth it is already ~0.9-1.0: basin < +-0.5 mm, while
   picks are off by ~1.5 mm. The envelope misfit (basin +-2 mm) fixes the outer surface but barely feels thickness; the L2 stage
   started cycle-skipped (0.75-0.99) and settled in local minima.
2. **Model error > thickness signal.** True curves only reach L2 misfit 0.43-0.74 (diploe, sinuses, muscle in the "scalp", coarse
   solver). A 5-curve model with a diploe layer was worse: the data preferred no diploe, since sharp 2300/2800 m/s interfaces make
   echoes the real patchy diploe does not.
3. **Wrong thickness for focusing.** Echo timing gives travel-time-equivalent thickness; focusing needs phase-equivalent thickness
   (skull_model REPORT); diploe makes them differ by ~0.5x the diploe thickness.
4. Low-passing to 0.7 MHz (for the fast coarse solver) removes most inner-table information.

## Possibly useful
`val_outer.npz`: per-element FWI outer bone surface depth (and skin depth) for the 10 val slices, MAE 0.99 mm (0.30-0.64 mm on 7),
to combine with a thickness estimator. Not tried for lack of time: a full-band, full-resolution stage (~50 s/gradient/slice)
started from a learned thickness.

Files: solver2.py fwd.py fwdc.py tr.py evalgpu.py model.py invert.py refine.py eval_val.py kwave_eval.py final_fig.py,
inv_valA.npz, inv_valA_gpueval.csv, inv_valA_phases.npz, logs log_*.txt.
