# classic/: physics-only skull mapping from the broadband echo (no learning)

**Result in one line:** __HEADLINE__

## What the pipeline does (all in `classic/`, no trained model)
1. **Deconvolution** (`core.py`). Each element's `bb0` echo (water reference already removed) is Wiener-deconvolved with
   the echo of a flat water/bone half-space. That echo came from 2 calibration k-Wave sims (`cal.py`, depths 5 and 15 mm).
   After this step every interface is a short spike at its two-way time, with the sign of its reflection coefficient.
2. **Migration image, stage 1** (`migrate.py:image1`). Plane-wave delay-and-sum at 1500 m/s on a 0.3 x 0.1 mm grid
   (F-number 0.8 receive aperture). The outer bone surface is tracked as the strongest positive ridge, with a dynamic-programming
   (Viterbi) path across columns that penalises jumps. The skin is the *earliest* positive echo more than 1 mm above the bone.
3. **Migration image, stage 2, refraction-aware** (`image2`). The region below the picked outer surface is imaged at bone
   speed. Transmit and receive times are computed with Fermat's principle through the picked surface (minimum over all
   surface points). The inner table is tracked as a **negative**-polarity ridge (bone -> brain, r = -0.55), again with
   Viterbi across columns, at least 1.5 mm below the outer surface, plus a 15-column median filter.
4. **Phases with zero k-Wave sims** (`helm.py`, `phasemodel.py`). Layered skull (water | scalp 1610 | bone | brain 1530),
   then a sparse-LU **500 kHz Helmholtz solve** (PML, variable density, power-law absorption at 500 kHz) from the target.
   The phase at each element gives the TR phases. Check: Helmholtz through the TRUE slices reproduces the k-Wave oracle TR phases
   to 7-13 deg RMS (coherence 0.98-0.99). The 2nd-order FD dispersion is 8 deg vs naive in water. One solve is ~5 s of CPU,
   compared with a k-Wave TR sim. `classic_TR` runs the same estimated skull through k-Wave TR for comparison.

Hyperparameters (DP penalties, gain, min thickness, scalp threshold, smoothing, bone imaging/model speed 2700 m/s) were
chosen on training files only (proc + ernie_fit), using thickness MAE and the 500 kHz phase coherence
|mean exp(i(phi - phi_oracle))| from Helmholtz phases (no sims). Validation ernie was only checked.
The test slices were used once, at the end.

## TEST results (12 held-out occipital ernie slices, real k-Wave `common.evaluate`)
__TABLE__

## Validation (ernie_val, 0 sims; reciprocity with the GPU H_true cache, fwi/evalgpu.py)
__VAL__

## What did NOT work (negative results)
- **Per-element 1D picking without migration** (`core.estimate`): the deconvolved trace has a strong negative side-lobe
  right after the outer echo, and the first diploe echo is also negative. Picks were biased thin: d2 MAE 3.6 mm on the first 13 files.
  Migration with Viterbi tracking brought this to ~1.0 mm median on ernie_fit.
- **Velocity analysis** (choosing the bone speed per skull from the sharpness of the stage-2 image): the stack amplitude and
  the image energy only grow with the imaging speed. They carry no usable focus information, so the speed is global (2700 m/s).
- **Muting the outer echo before stage 2**: no change.
- **Diploe correction** (coordinator's finding: the focusing thickness is d_peq = d_equiv - 0.479 d_diploe). I estimated d_diploe
  from the negative (outer table -> diploe) and positive (diploe -> inner table) pair inside the bone image. On diploe-rich
  procedural skulls this underestimated the diploe 2-4x (true 2.6-6.2 mm, estimated 0.7-2.2 mm) and lowered the phase
  coherence (p1003: 0.57 -> 0.28; p1: 0.82 -> 0.64). The ernie training/validation slices have almost no diploe
  (mean < 0.1 mm), so the correction cannot be validated on ernie. It is NOT used in the test method.
- **Thick diploic bone is the main failure.** On the THICK procedural skulls (p1001/p1003/p1005, 3-6 mm diploe) the
  inner-table pick misses by 4.7-6.5 mm. The deepest negative echo is weak there, so the tracker locks onto diploe echoes.
  Frontal sinus slices (e148_160/175/190) and the z=160/172 vertex slices with 11-18 mm scalp and steep bone fail the same way.
- **Global thickness shrink, per-slice median thickness** (a single robust thickness per slice): both worse. Per-element
  variation matters.

## Caveats
- Sim budget used: 2 calibration pings + 12 fire (classic_helm) + __TRSIMS__. Test echoes came from the shared cache.
- The `thickness_mae_mm` column is |d2_equiv(est) - truth[:,3]| averaged over the 64 elements.
- The coherence proxy and the reciprocity estimate weight all elements equally (or by |H|). Real fires can differ by a few points.
- The method is deterministic and needs no training data, but its hyperparameters were tuned on simulated data with the same
  tissue properties as the test (no speed mismatch, no noise).

## Files
- `run_test.py` (final pipeline), `migrate.py` (images + picking), `core.py` (deconvolution, DP), `helm.py` (500 kHz Helmholtz),
  `phasemodel.py`, `cal.py` / `cal_bb0.npz`, `val_pct.py`, `figure.py`. The `t_*.py` files are the experiments.
- `test_phases.npz`: `classic_helm__<slice>`, `classic_TR__<slice>` (6 slices), `classic_helm__val__<id>` (13 val slices).
- `test_estimates.npz`: per slice `__d0, __d1, __d2_equiv, __d2_geom, __est64` (d0, d1, d2_equiv: the input format of
  common.layered_phases), the surfaces on 0.3 mm columns, the migrated images, `__truth`.
- `classic_summary.png`: migrated echo images with picked vs true surfaces (3 test slices) and the per-slice focusing bars.
- `../results/classic_test.csv`.
