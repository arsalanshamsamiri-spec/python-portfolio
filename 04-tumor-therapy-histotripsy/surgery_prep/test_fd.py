"""Validation: uniform bar 40x20x20 voxels (2 mm), sigma=0.5, current 1 mA through end faces.
Analytic E = I/(sigma*A) = 1e-3/(0.5*(0.04*0.04)) = 1.25 V/m."""
import numpy as np, fd_core as F
sig = np.zeros((44, 24, 24)); sig[2:42, 2:22, 2:22] = 0.5
s = F.Solver(sig)
pts1 = np.argwhere(np.zeros_like(sig, bool) | (np.indices(sig.shape)[0] == 2) & (sig > 0))
pts2 = np.argwhere((np.indices(sig.shape)[0] == 41) & (sig > 0))
x, it = s.solve(s.rhs([(pts1, 1e-3), (pts2, -1e-3)]))
E = F.efield(s.to_grid(x), sig > 0)
print("iters", it, "E mid (V/m):", E[22, 12, 12], "analytic 1.25")
assert abs(E[22, 12, 12, 0] - 1.25) < 0.01
# two-layer bar: sigma 0.5 | 0.05 ; E must jump by 10x at the interface, current conserved
sig2 = sig.copy(); sig2[22:42] = np.where(sig[22:42] > 0, 0.05, 0)
s2 = F.Solver(sig2); x, _ = s2.solve(s2.rhs([(pts1, 1e-3), (pts2, -1e-3)]))
E2 = F.efield_flux(s2.to_grid(x), sig2)
print("flux E at 21 (0.5 S/m side):", E2[21, 12, 12, 0], "expected 1.25; at 22:", E2[22, 12, 12, 0], "expected 12.5")
Ec = F.efield(s2.to_grid(x), sig2 > 0); print("central-diff at 21 (artefact):", Ec[21, 12, 12, 0])
