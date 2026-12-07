"""Smooth-curve skull parametrisation -> differentiable medium (c, rho, alpha) on the echo grid / focusing grid."""
import numpy as np, torch
AR = 10; DXMM = 0.3; NY = 256
Y_MM = (np.arange(NY) - NY // 2) * DXMM
NK = 12
KNOTS = np.linspace(-26, 26, NK)
# layer properties (c, rho, alpha dB/MHz^1.5/cm): water, scalp, outer table, diploe, inner table, brain
LAYERS = [(1500, 1000, 0.0022), (1610, 1090, 0.8), (2800, 1850, 8.0), (2300, 1700, 8.0), (2800, 1850, 8.0), (1546, 1046, 0.6)]
NAMES = ["z_skin", "t_scalp", "t_out", "t_dip", "t_in"]


def interp_matrix(sigma_mm=1.5):
    """(NY, NK) matrix: linear interpolation of knot values to every column (clamped), then Gaussian smoothing."""
    W = np.zeros((NY, NK))
    for j in range(NY):
        y = np.clip(Y_MM[j], KNOTS[0], KNOTS[-1]); k = min(np.searchsorted(KNOTS, y) - 1, NK - 2); k = max(k, 0)
        f = (y - KNOTS[k]) / (KNOTS[k + 1] - KNOTS[k]); W[j, k] += 1 - f; W[j, k + 1] += f
    G = np.exp(-0.5 * ((Y_MM[:, None] - Y_MM[None, :]) / sigma_mm) ** 2); G /= G.sum(1, keepdims=True)
    return G @ W


LAYERS3 = [(1500, 1000, 0.0022), (1610, 1090, 0.8), (2800, 1850, 8.0), (1546, 1046, 0.6)]


class Curves:
    """nc = 5: skin depth, scalp, outer table, diploe, inner table.  nc = 3: skin depth, scalp, bone (one layer, 2800 m/s)"""
    def __init__(self, dev="mps", nc=5):
        self.nc = nc
        self.W = torch.tensor(interp_matrix(), dtype=torch.float32, device=dev)
        self.props = torch.tensor(LAYERS if nc == 5 else LAYERS3, dtype=torch.float32, device=dev)
        self.dev = dev

    def boundaries(self, theta):
        """theta (B, 5, NK) knot values in mm -> boundaries (B, 5, NY) depth below array (mm), monotone"""
        v = theta @ self.W.T                                  # (B, 5, NY)
        z0 = v[:, :1]; t = torch.nn.functional.softplus(v[:, 1:] * 4) / 4   # thicknesses >= 0 (smooth)
        return torch.cat([z0, z0 + torch.cumsum(t, 1)], 1)

    def medium(self, theta, nx=160):
        """partial-volume rendering of the 6 layers -> c, rho, alpha (B, nx, NY)"""
        b = self.boundaries(theta)                           # (B, nc, NY)
        z = (torch.arange(nx, device=self.dev, dtype=torch.float32) - AR) * DXMM   # cell centre depth
        # fraction of each cell lying below each boundary
        below = torch.clamp((z[None, None, :, None] + DXMM / 2 - b[:, :, None, :]) / DXMM, 0, 1)   # (B,5,nx,NY)
        fr = torch.cat([1 - below[:, :1], below[:, :-1] - below[:, 1:], below[:, -1:]], 1)        # (B,6,nx,NY)
        fr = fr.clamp(min=0)
        out = torch.einsum("blxy,lp->bpxy", fr, self.props)
        c, rho, a = out[:, 0], out[:, 1], out[:, 2]
        # array row and above stays water
        return c, rho, a

    def layers64(self, theta, cols):
        """(B, 64, 4): water gap, soft, bone (geometric), equivalent bone at 2800 m/s"""
        b = self.boundaries(theta).detach().cpu().numpy()[:, :, cols]
        if self.nc == 5:
            eq = (b[:, 2] - b[:, 1]) + (b[:, 3] - b[:, 2]) * 2800 / 2300 + (b[:, 4] - b[:, 3]); bone = b[:, 4] - b[:, 1]
        else:
            bone = eq = b[:, 2] - b[:, 1]
        return np.stack([b[:, 0], b[:, 1] - b[:, 0], bone, eq], -1)


def fit_theta_to_truth(g, iters=300):
    """least-squares knot values from the true layer table (only for checks / an 'oracle-geometry' reference)."""
    pass
