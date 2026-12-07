"""Differentiable 2D k-space pseudo-spectral acoustic solver in PyTorch (MPS), a re-implementation of
k-Wave's kspaceFirstOrder2D (first-order, staggered grid, k-space corrected, power-law absorption,
outside PML of 20 cells, additive pressure source with source kappa) for the echo setup of common.ping_raw.
Batch dimension = several media at once.  Checkpointed in time so memory stays small."""
import numpy as np, torch, math
from torch.utils.checkpoint import checkpoint

DX = 0.3e-3
DT = 0.3 * DX / 2800.0
PML = 20
PML_ALPHA = 2.0
C_REF = 2800.0
Y_POW = 1.5


def _pml(n, dx, dt, c, staggered, PML=20):
    # k-Wave getPML (one side then mirrored), applied outside the grid
    x = np.arange(1, PML + 1, dtype=float)
    if staggered: x = x + 0.5
    left = PML_ALPHA * (c / dx) * ((x - PML - 1) / (0 - PML)) ** 4
    left = np.exp(-left * dt / 2)
    right = np.flip(left) if not staggered else None
    # k-Wave: pml_left for x positions 1..N; right side is the flipped profile
    xr = np.arange(1, PML + 1, dtype=float)
    if staggered: xr = xr + 0.5
    rr = PML_ALPHA * (c / dx) * ((xr) / PML) ** 4
    rr = np.exp(-rr * dt / 2)
    out = np.ones(n)
    out[:PML] = left
    out[-PML:] = rr
    return out


class Solver:
    def __init__(self, nx, ny, dev="mps", dt=DT, dx=DX, c_ref=C_REF, pml=(20, 22)):
        self.nx0, self.ny0 = nx, ny
        self.pmx, self.pmy = pml
        self.NX, self.NY = nx + 2 * pml[0], ny + 2 * pml[1]
        self.dev, self.dt, self.dx, self.c_ref = dev, dt, dx, c_ref
        NX, NY = self.NX, self.NY
        kx = 2 * np.pi * np.fft.fftfreq(NX, dx)             # full axis 0
        ky = 2 * np.pi * np.fft.rfftfreq(NY, dx)            # half axis 1
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        K = np.sqrt(KX ** 2 + KY ** 2)
        kappa = np.sinc(c_ref * K * dt / 2 / np.pi)          # np.sinc(x)=sin(pi x)/(pi x)
        skappa = np.cos(c_ref * K * dt / 2)
        f = lambda a: torch.tensor(a, dtype=torch.complex64, device=dev)
        self.dxp = f(1j * KX * np.exp(1j * KX * dx / 2) * kappa)
        self.dxn = f(1j * KX * np.exp(-1j * KX * dx / 2) * kappa)
        self.dyp = f(1j * KY * np.exp(1j * KY * dx / 2) * kappa)
        self.dyn = f(1j * KY * np.exp(-1j * KY * dx / 2) * kappa)
        self.skappa = f(skappa)
        with np.errstate(divide="ignore"):
            n1 = np.where(K > 0, K ** (Y_POW - 2), 0.0); n2 = np.where(K > 0, K ** (Y_POW - 1), 0.0)
        self.nab1, self.nab2 = f(n1), f(n2)
        r = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        px = _pml(NX, dx, dt, c_ref, False, self.pmx); pxs = _pml(NX, dx, dt, c_ref, True, self.pmx)
        py = _pml(NY, dx, dt, c_ref, False, self.pmy); pys = _pml(NY, dx, dt, c_ref, True, self.pmy)
        self.px, self.pxs = r(px)[:, None], r(pxs)[:, None]
        self.py, self.pys = r(py)[None, :], r(pys)[None, :]

    def expand(self, a):
        """(B, nx, ny) -> (B, NX, NY) by edge replication (k-Wave expand_matrix)"""
        return torch.nn.functional.pad(a[:, None], (self.pmy, self.pmy, self.pmx, self.pmx), mode="replicate")[:, 0]

    def medium(self, c, rho, alpha_db):
        """c, rho, alpha_db: (B, nx, ny) torch tensors -> dict of expanded coefficients"""
        c, rho, al = self.expand(c), self.expand(rho), self.expand(alpha_db)
        rsx = rho.clone(); rsx[:, :-1] = 0.5 * (rho[:, :-1] + rho[:, 1:])
        rsy = rho.clone(); rsy[:, :, :-1] = 0.5 * (rho[:, :, :-1] + rho[:, :, 1:])
        a_np = 100 * al * (1e-6 / (2 * math.pi)) ** Y_POW / (20 * math.log10(math.e))
        tau = -2 * a_np * c ** (Y_POW - 1)
        eta = 2 * a_np * c ** Y_POW * math.tan(math.pi * Y_POW / 2)
        return dict(c2=c ** 2, rho=rho, irx=self.dt / rsx, iry=self.dt / rsy, tau=tau, eta=eta)

    def _steps(self, state, med, src_seg, src_idx, rec_idx, src_scale):
        ux, uy, rx, ry, p = state
        F, iF = torch.fft.rfft2, lambda X: torch.fft.irfft2(X, s=(self.NX, self.NY))
        outs = []
        for n in range(src_seg.shape[0]):
            P = F(p)
            ux = self.pxs * (self.pxs * ux - med["irx"] * iF(self.dxp * P))
            uy = self.pys * (self.pys * uy - med["iry"] * iF(self.dyp * P))
            dux = iF(self.dxn * F(ux)); duy = iF(self.dyn * F(uy))
            rx = self.px * (self.px * rx - self.dt * med["rho"] * dux)
            ry = self.py * (self.py * ry - self.dt * med["rho"] * duy)
            s = src_seg[n] * src_idx           # src_idx = filtered spatial pattern (scaled), src_seg (nt,)
            rx = rx + s; ry = ry + s
            rs = rx + ry
            p = med["c2"] * (rs + med["tau"] * iF(self.nab1 * F(med["rho"] * (dux + duy)))
                             - med["eta"] * iF(self.nab2 * F(rs)))
            outs.append(p.reshape(p.shape[0], -1)[:, rec_idx])
        return (ux, uy, rx, ry, p), torch.stack(outs, -1)

    def run(self, med, src_rc, src_sig, rec_rc, nt, seg=32, ckpt=True, c0_src=1500.0):
        """src_rc/rec_rc: (rows, cols) index arrays in the ORIGINAL grid; src_sig (nsrc, nt) torch.
        Returns (B, nrec, nt) recorded pressure."""
        B = med["c2"].shape[0]
        flat = lambda rc: torch.tensor((np.asarray(rc[0]) + self.pmx) * self.NY + np.asarray(rc[1]) + self.pmy, device=self.dev)
        ri = flat(rec_rc)
        scale = 2 * self.dt / (2 * c0_src * self.dx)
        # one common source signal for all source points (unsteered plane-wave ping): precompute the kappa-filtered pattern
        pat = np.zeros((self.NX, self.NY), np.float32)
        pat[np.asarray(src_rc[0]) + self.pmx, np.asarray(src_rc[1]) + self.pmy] = 1
        pat = torch.tensor(pat, device=self.dev)[None]
        si = torch.fft.irfft2(self.skappa * torch.fft.rfft2(pat), s=(self.NX, self.NY)) * scale
        src_sig = src_sig if src_sig.dim() == 1 else src_sig[0]
        scale = 1.0
        z = torch.zeros(B, self.NX, self.NY, device=self.dev)
        state = (z, z, z, z, z)
        recs = []
        for t0 in range(0, nt, seg):
            ss = src_sig[t0:t0 + seg]
            if ckpt and torch.is_grad_enabled():
                out = checkpoint(lambda *a: self._flat(*a, med=med, si=si, ri=ri, scale=scale), *state, ss, use_reentrant=False)
                state, r = out[:5], out[5]
            else:
                state, r = self._steps(state, med, ss, si, ri, scale)
            recs.append(r)
        return torch.cat(recs, -1)

    def _flat(self, ux, uy, rx, ry, p, ss, med, si, ri, scale):
        st, r = self._steps((ux, uy, rx, ry, p), med, ss, si, ri, scale)
        return (*st, r)
