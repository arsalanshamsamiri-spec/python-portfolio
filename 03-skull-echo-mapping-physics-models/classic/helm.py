"""Frequency-domain (500 kHz) Helmholtz solver: 'time reversal without k-Wave'.
Solve div(1/rho grad p) + k^2/rho p = -delta(target) with a PML, read the phase at the 64 elements.
phases = angle(p_elem) (e^{-i w t} convention) -> same convention as m.tr_phases / naive_phases.
Cost: one sparse LU of ~100k unknowns (~1-2 s), no k-Wave sim."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DX = 0.3e-3
F0 = 500e3
NPML = 24
ARRAY_ROW, NY, NX = 10, 256, 256
N_EL, PITCH = 64, 0.75
ELEM_COLS = (NY // 2 + (np.arange(N_EL) - (N_EL - 1) / 2) * PITCH / (DX * 1e3)).round().astype(int)
TARGET = (ARRAY_ROW + 150, NY // 2)


def _stretch(n, npml, w):
    s = np.ones(n, complex)
    sig_max = 3.0 * 1500 / (npml * DX) * 2.0
    for i in range(npml):
        d = (npml - i) / npml
        s[i] = 1 + 1j * sig_max * d ** 2 / w
        s[n - 1 - i] = 1 + 1j * sig_max * d ** 2 / w
    return s


def solve(c, rho, alpha, f=F0, src=TARGET, rows=None):
    """c, rho (SI), alpha in dB/(MHz^1.5 cm) on the NX x NY grid. Returns complex field (NX x NY)."""
    w = 2 * np.pi * f
    P = NPML
    cp = np.pad(c, P, mode="edge"); rp = np.pad(rho, P, mode="edge"); ap = np.pad(alpha, P, mode="edge")
    nx, ny = cp.shape
    a_np = ap * (f / 1e6) ** 1.5 * 100 / 8.686          # Np/m
    k = w / cp + 1j * a_np
    kap = k ** 2 / rp
    sx = _stretch(nx, P, w); sy = _stretch(ny, P, w)
    # half-point quantities
    sxh = 0.5 * (sx[:-1] + sx[1:]); syh = 0.5 * (sy[:-1] + sy[1:])
    bx = 2.0 / (rp[:-1, :] + rp[1:, :]) / sxh[:, None]      # (nx-1, ny)
    by = 2.0 / (rp[:, :-1] + rp[:, 1:]) / syh[None, :]      # (nx, ny-1)
    h2 = DX * DX
    idx = np.arange(nx * ny).reshape(nx, ny)
    diag = kap.astype(complex).copy()
    I, J, V = [], [], []
    # x-direction
    cx = bx / sx[:-1, None] / h2      # coupling from (i,j) to (i+1,j), scaled by 1/sx at i
    cx2 = bx / sx[1:, None] / h2      # coupling from (i+1,j) to (i,j), scaled by 1/sx at i+1
    diag[:-1, :] -= cx; diag[1:, :] -= cx2
    I += [idx[:-1, :].ravel(), idx[1:, :].ravel()]; J += [idx[1:, :].ravel(), idx[:-1, :].ravel()]; V += [cx.ravel(), cx2.ravel()]
    cy = by / sy[None, :-1] / h2
    cy2 = by / sy[None, 1:] / h2
    diag[:, :-1] -= cy; diag[:, 1:] -= cy2
    I += [idx[:, :-1].ravel(), idx[:, 1:].ravel()]; J += [idx[:, 1:].ravel(), idx[:, :-1].ravel()]; V += [cy.ravel(), cy2.ravel()]
    I.append(idx.ravel()); J.append(idx.ravel()); V.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(nx * ny, nx * ny))
    b = np.zeros(nx * ny, complex); b[idx[src[0] + P, src[1] + P]] = -1.0 / h2
    p = spla.spsolve(A, b).reshape(nx, ny)
    return p[P:-P, P:-P]


def phases(c, rho, alpha):
    p = solve(c, rho, alpha)
    return np.angle(p[ARRAY_ROW, ELEM_COLS]), np.abs(p[ARRAY_ROW, ELEM_COLS])
