"""Differentiable 2D k-space pseudo-spectral acoustic solver (PyTorch, Apple MPS).
Re-implements k-Wave kspaceFirstOrder2D: first-order split-field equations on a staggered grid,
k-space correction kappa = sinc(c_ref k dt/2), power-law absorption (tau/eta fractional Laplacian form),
PML outside the grid (k-Wave getPML profile, alpha=2), additive pressure source filtered by cos(c_ref k dt/2).
Speed trick: complex packing of two real fields per FFT -> 6 complex FFTs per step instead of 10 real pairs.
Batch dimension = several media at once; gradient checkpointing per time segment."""
import numpy as np, torch, math
from torch.utils.checkpoint import checkpoint

DX = 0.3e-3
DT0 = 0.3 * DX / 2800.0
PML_ALPHA = 2.0
Y_POW = 1.5


def getpml(n, dx, dt, c, staggered, npml):
    x = np.arange(1, npml + 1, dtype=float) + (0.5 if staggered else 0.0)
    left = np.exp(-PML_ALPHA * (c / dx) * ((x - npml - 1) / (0 - npml)) ** 4 * dt / 2)
    right = np.exp(-PML_ALPHA * (c / dx) * (x / npml) ** 4 * dt / 2)
    out = np.ones(n); out[:npml] = left; out[-npml:] = right
    return out


class Solver:
    def __init__(self, nx, ny, dev="mps", dt=DT0, dx=DX, c_ref=2800.0, pml=(20, 22)):
        self.nx0, self.ny0, (self.pmx, self.pmy) = nx, ny, pml
        self.NX, self.NY = nx + 2 * self.pmx, ny + 2 * self.pmy
        self.dev, self.dt, self.dx = dev, dt, dx
        NX, NY = self.NX, self.NY
        kx = 2 * np.pi * np.fft.fftfreq(NX, dx); ky = 2 * np.pi * np.fft.fftfreq(NY, dx)
        # k-Wave uses the Nyquist bin as negative; fftfreq does that too for even n
        KX, KY = np.meshgrid(kx, ky, indexing="ij"); K = np.hypot(KX, KY)
        kap = np.sinc(c_ref * K * dt / 2 / np.pi)
        C = lambda a: torch.tensor(a, dtype=torch.complex64, device=dev)
        R = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
        self.dxp = C(1j * KX * np.exp(1j * KX * dx / 2) * kap)
        self.dyp = C(1j * KY * np.exp(1j * KY * dx / 2) * kap)
        self.dxn = C(1j * KX * np.exp(-1j * KX * dx / 2) * kap)
        self.dyn = C(1j * KY * np.exp(-1j * KY * dx / 2) * kap)
        self.skap = C(np.cos(c_ref * K * dt / 2))
        with np.errstate(divide="ignore"):
            n1 = np.where(K > 0, K ** (Y_POW - 2), 0.0); n2 = np.where(K > 0, K ** (Y_POW - 1), 0.0)
        self.na, self.nb = C((n1 + n2) / 2), C((n1 - n2) / 2)
        self.px = R(getpml(NX, dx, dt, c_ref, False, self.pmx))[:, None]
        self.pxs = R(getpml(NX, dx, dt, c_ref, True, self.pmx))[:, None]
        self.py = R(getpml(NY, dx, dt, c_ref, False, self.pmy))[None, :]
        self.pys = R(getpml(NY, dx, dt, c_ref, True, self.pmy))[None, :]

    @staticmethod
    def negk(Z):
        """Z(-k) for a 2D fft over the last two dims"""
        return torch.roll(torch.flip(Z, (-2, -1)), (1, 1), (-2, -1))

    def expand(self, a):
        return torch.nn.functional.pad(a[:, None], (self.pmy, self.pmy, self.pmx, self.pmx), mode="replicate")[:, 0]

    def medium(self, c, rho, alpha_db):
        c, rho, al = self.expand(c), self.expand(rho), self.expand(alpha_db)
        rsx = torch.cat([0.5 * (rho[:, :-1] + rho[:, 1:]), rho[:, -1:]], 1)
        rsy = torch.cat([0.5 * (rho[:, :, :-1] + rho[:, :, 1:]), rho[:, :, -1:]], 2)
        a_np = 100 * al * (1e-6 / (2 * math.pi)) ** Y_POW / (20 * math.log10(math.e))
        return dict(c2=c ** 2, rho=rho, irx=self.dt / rsx, iry=self.dt / rsy,
                    tau=-2 * a_np * c ** (Y_POW - 1), eta=2 * a_np * c ** Y_POW * math.tan(math.pi * Y_POW / 2))

    def _steps(self, ux, uy, rx, ry, p, sig, med, pat, ri):
        F, iF = torch.fft.fft2, torch.fft.ifft2
        outs = []
        for n in range(sig.shape[0]):
            P = F(p.to(torch.complex64))
            g = iF(self.dxp * P + 1j * (self.dyp * P))
            ux = self.pxs * (self.pxs * ux - med["irx"] * g.real)
            uy = self.pys * (self.pys * uy - med["iry"] * g.imag)
            Z = F(torch.complex(ux, uy)); Zn = self.negk(Z).conj_physical()
            Ux, Uy = (Z + Zn) / 2, (Z - Zn) / 2j
            d = iF(self.dxn * Ux + 1j * (self.dyn * Uy))
            dux, duy = d.real, d.imag
            s = sig[n] * pat
            rx = self.px * (self.px * rx - self.dt * med["rho"] * dux) + s
            ry = self.py * (self.py * ry - self.dt * med["rho"] * duy) + s
            rs = rx + ry
            W = F(torch.complex(med["rho"] * (dux + duy) * 1.6e-7, rs))   # scale ~1/omega so both parts are similar size (fp32 leak)
            ab = iF(self.na * W + self.nb * self.negk(W).conj_physical())
            p = med["c2"] * (rs + med["tau"] * 6.25e6 * ab.real - med["eta"] * ab.imag)
            outs.append(p.reshape(p.shape[0], -1)[:, ri])
        return ux, uy, rx, ry, p, torch.stack(outs, -1)

    def run(self, med, src_rc, sig, rec_rc, seg=32, c0_src=1500.0, ckpt=True):
        """sig: (nt,) common source signal for all source points. Returns (B, nrec, nt)."""
        B = med["c2"].shape[0]; nt = sig.shape[0]
        ri = torch.tensor((np.asarray(rec_rc[0]) + self.pmx) * self.NY + np.asarray(rec_rc[1]) + self.pmy, device=self.dev)
        pat = np.zeros((self.NX, self.NY), np.float32)
        pat[np.asarray(src_rc[0]) + self.pmx, np.asarray(src_rc[1]) + self.pmy] = 2 * self.dt / (2 * c0_src * self.dx)
        pat = torch.fft.ifft2(self.skap * torch.fft.fft2(torch.tensor(pat, device=self.dev).to(torch.complex64))).real[None]
        z = torch.zeros(B, self.NX, self.NY, device=self.dev)
        st = (z, z, z, z, z); recs = []
        for t0 in range(0, nt, seg):
            ss = sig[t0:t0 + seg]
            if ckpt and torch.is_grad_enabled():
                out = checkpoint(self._steps, *st, ss, med, pat, ri, use_reentrant=False)
            else:
                out = self._steps(*st, ss, med, pat, ri)
            st = out[:5]; recs.append(out[5])
        return torch.cat(recs, -1)
