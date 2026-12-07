"""thick_net: echo preprocessing + rich per-element skull targets (no sims here).

features(echoes) -> (C, 64, NTD) float32 network input
rich_layers(g)   -> (64, K) per-element targets (see TARGETS)
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
import importlib.util
_s = importlib.util.spec_from_file_location("skull_echo", LAB / "skull_echo.py")
m = importlib.util.module_from_spec(_s); _s.loader.exec_module(m)

DT = m.DT                      # 32 ns
NT_E = 1712
DS = 3                         # -> 96 ns
NTD = 576                      # padded downsampled length (571 -> 576)
PINGS = ("pw1200", "bb0")
DX_MM = m.DX * 1e3
BONE = [4, 7, 8]

# targets: indices 0..2 = (d_water, d_soft, d_peq) for skull_model.build_medium; the rest are extras
TARGETS = ["d_water", "d_soft", "d_peq", "d_equiv", "d_diploe", "d_span", "d_bone", "d_outer", "outer_slope"]
SLOPE_IDX = [8]
CBR = m.ASSUMED["brain"][0]


def _pulse(kind, t):
    if kind == "pw1200":
        f = 1.2e6; t0 = 1.5 / f; s = 0.6 / f
    else:
        f = 1.0e6; s = 0.35 / f; t0 = 3 * s
    return np.sin(2 * np.pi * f * (t - t0)) * np.exp(-((t - t0) / s) ** 2)


_W = {}


def wiener(kind, n=NT_E, eps=0.05):
    if kind not in _W:
        t = np.arange(n) * DT
        P = np.fft.rfft(_pulse(kind, t))
        _W[kind] = np.conj(P) / (np.abs(P) ** 2 + eps * np.abs(P).max() ** 2)
    return _W[kind]


def deconv(e, kind):
    e = np.asarray(e, np.float64)
    return np.fft.irfft(np.fft.rfft(e, axis=1) * wiener(kind, e.shape[1]), e.shape[1], axis=1)


def prep_one(e, kind):
    """deconvolve, low-pass/downsample, normalise by array max. -> (64, NTD)"""
    x = deconv(e, kind)
    n = x.shape[1] // DS * DS
    x = x[:, :n].reshape(x.shape[0], -1, DS).mean(2)
    x = x / (np.abs(x).max() + 1e-12)
    out = np.zeros((x.shape[0], NTD), np.float32); out[:, :min(NTD, x.shape[1])] = x[:, :NTD]
    return out


def features(echoes):
    """echoes: dict kind->(64,NT_E) raw (water-subtracted) echoes. Returns (2, 64, NTD) deconvolved channels."""
    return np.stack([prep_one(echoes[k], k) for k in PINGS]).astype(np.float32)


def rich_layers(g):
    """per-element targets (mm), same definitions as skull_model/core.elem_params (+ outer surface slope)."""
    g = np.asarray(g)
    if g.shape[0] < m.NX:
        e = np.ones((m.NX, g.shape[1]), np.uint8); e[:g.shape[0]] = g; g = e
    t = m.true_layers(g)
    out = np.zeros((64, len(TARGETS)))
    out[:, 0], out[:, 1], out[:, 3], out[:, 6] = t[:, 0], t[:, 1], t[:, 3], t[:, 2]
    AR = m.ARRAY_ROW
    for i, cc in enumerate(m.ELEM_COLS):
        col = g[AR:, cc]; fb = int(round((t[i, 0] + t[i, 1]) / 0.3)); n = int(round(t[i, 2] / 0.3))
        run = col[fb:fb + n]; d8 = np.nonzero(run == 8)[0]
        if len(d8): out[i, 7] = d8[0] * 0.3; out[i, 4] = len(d8) * 0.3
        else: out[i, 7] = t[i, 2]
        b = np.nonzero(np.isin(col[fb:fb + 100], BONE))[0]; nn_ = b[-1] + 1
        out[i, 5] = nn_ * 0.3
        cs = np.array([m.PROPS[k][0] for k in col[fb:fb + nn_]])
        out[i, 2] = (0.3 * (1 / cs - 1 / CBR)).sum() / (1 / 2800.0 - 1 / CBR)
    y = m.Y_MM[m.ELEM_COLS]
    out[:, 8] = np.gradient(out[:, 0] + out[:, 1], y)
    return out
