# GPU (Apple MPS) acoustic tools — no k-Wave CPU time needed

All in `echo_lab/fwi/`. Run from `echo_lab/` with `./run.sh your_script.py` and `sys.path.insert(0, "fwi")`.
Keep GPU memory < 2 GB (the batch sizes below are safe). The GPU is shared: expect 1-2 min per call under load.

## Solver
`solver2.py`: PyTorch re-implementation of k-Wave kspaceFirstOrder2D (k-space PSTD, staggered grid, power-law absorption,
k-Wave PML, additive source with source-kappa). Differentiable (checkpointed). Validated against k-Wave:
- echoes (`fwd.Echo`, mirrors `common.ping_raw`, water reference subtracted by you): corr 0.993-0.995 (bb0), 0.998-0.999 (pw1200), gain 1.00
- TR phases (`tr.py`): 0-1.4 deg vs the k-Wave oracle phases in data/*.npz (one slice 14.7 deg, efficiency still 0.986)

## TR phases through any medium (replaces `common.tr_phases_medium`, 0 sims)
```python
import numpy as np, torch, tr
T = lambda x: torch.tensor(np.asarray(x, np.float32), device="mps")
# c, rho, alpha: lists of 256x256 numpy arrays (batch of up to ~4)
H = tr.transfer(T(c_list), T(rho_list), T(a_list))     # (B, 64) complex, target -> element
phases = -np.angle(H)                                    # = TR phases (same convention as m.tr_phases)
```

## Focusing estimate on a slice (replaces `common.evaluate`, 0 sims, by reciprocity)
```python
import evalgpu as EG
Htrue = EG.H_true([(name, (z, ang))])        # cached in fwi/cache/H_<name>.npy (TR through the TRUE slice)
pct = EG.at_target_pct(Htrue[0], phases)     # ~ evaluate(g, phases)["at_target_pct"]
eff = EG.eff(Htrue[0], phases)               # 1.0 = oracle TR
```
`at_target_pct` uses K = 0.10831 from skull_model/core.py (valid when the target pixel is white/grey matter; reciprocity
checked there against real fires within ~0.3 points). Only at_target is estimated, not peak/shift.
Use it for VALIDATION / model selection; report final TEST numbers with the real `common.evaluate`.

## Echo forward model
`fwd.Echo().raw(c, rho, a, "bb0")` on 160x256 (full res, ~7 s/sim at batch 4); `fwdc.EchoC(2)` coarse 0.6 mm version
(5x faster, valid below ~0.7 MHz, needs ~80 ns static shift vs k-Wave).
