"""Phase-net: map the helmet's own echoes DIRECTLY to the 64 focusing phases at 500 kHz (no skull model).

Input  : echoes dict {"pw1200": 64xNT, "bb0": 64xNT, ...} (water reference removed, dt = common.DT)
Output : 64 phases (radians) = naive_phases + predicted correction.

Network: 2D CNN over (element x time) on Wiener-deconvolved echoes (one channel per ping), pooled over time,
then a 1D CNN over the elements (with the element position as an extra channel) -> (cos, sin) of the
correction relative to naive per element. Loss is offset-invariant: 1 - |mean exp(i(pred - target))|
(+ neighbour phase-gradient term + auxiliary skull-layer regression).

Usage:  from phase_net.model import predict;  ph = predict({"pw1200": e1, "bb0": e2})
"""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))

DT = 0.3 * 0.3e-3 / 2 / 2800.0     # = common.DT (32 ns)
DS = 3                              # downsample to 96 ns
NT = 1712
F0 = 500e3


def _pulse(kind, t):                # identical to common._pulse
    if kind == "pw1200":
        f = 1.2e6; t0 = 1.5 / f; s = 0.6 / f
    else:
        f = 1.0e6; s = 0.35 / f; t0 = 3 * s
    return np.sin(2 * np.pi * f * (t - t0)) * np.exp(-((t - t0) / s) ** 2)


_W = {}


def deconvolve(e, kind, eps=0.05):
    n = e.shape[1]
    if (kind, n) not in _W:
        t = np.arange(n) * DT
        P = np.fft.rfft(_pulse(kind, t))
        _W[(kind, n)] = np.conj(P) / (np.abs(P) ** 2 + eps * np.abs(P).max() ** 2)
    return np.fft.irfft(np.fft.rfft(e, axis=1) * _W[(kind, n)], n, axis=1)


def features(echoes, pings=("pw1200", "bb0"), align=False):
    """-> float32 array (len(pings), 64, NT//DS). Each ping normalised by its own max |.| over the array."""
    out = []
    for k in pings:
        e = deconvolve(np.asarray(echoes[k], np.float64), k)
        n = e.shape[1] // DS * DS
        e = e[:, :n].reshape(e.shape[0], -1, DS).mean(2)
        e = e / (np.abs(e).max() + 1e-30)
        out.append(e)
    x = np.stack(out).astype(np.float32)
    x = np.pad(x, ((0, 0), (0, 0), (0, max(0, 640 - x.shape[2]))))[:, :, :640]   # 640 samples (61 us), MPS-friendly
    if align:   # shift each element so its first strong echo (from the first ping) sits at sample 20; keep shift as extra channel
        env = np.abs(x[0]); L = x.shape[2]; xa = np.zeros_like(x); sh = np.zeros((1, x.shape[1], L), np.float32)
        for i in range(x.shape[1]):
            t0 = int(np.argmax(env[i] > 0.3 * env[i].max())); s = t0 - 20
            if s >= 0: xa[:, i, :L - s] = x[:, i, s:]
            else: xa[:, i, -s:] = x[:, i, :L + s]
            sh[0, i, :] = t0 / L
        x = np.concatenate([xa, sh])
    return x


def naive_phases():
    DX = 0.3e-3; NY = 256; AR = 10
    elem = (NY // 2 + (np.arange(64) - 31.5) * 0.75 / (DX * 1e3)).round().astype(int)
    ymm = (np.arange(NY) - NY // 2) * DX * 1e3
    tx = (AR + int(round(45.0 / (DX * 1e3)))) * DX * 1e3; ax = AR * DX * 1e3
    d = np.hypot(tx - ax, ymm[NY // 2] - ymm[elem]) * 1e-3
    return 2 * np.pi * F0 * (d - d.max()) / 1500.0


class PhaseNet(nn.Module):
    def __init__(self, cin=2, w=32, nout_aux=4, drop=0.1, delay=False):
        super().__init__()
        def blk(a, b, kt, st):
            return nn.Sequential(nn.Conv2d(a, b, (3, kt), padding=(1, kt // 2), stride=(1, st)), nn.BatchNorm2d(b), nn.GELU())
        self.enc = nn.Sequential(blk(cin, w, 11, 4), blk(w, 2 * w, 7, 2), blk(2 * w, 2 * w, 5, 2),
                                 blk(2 * w, 2 * w, 5, 2))
        self.tpool = nn.AdaptiveAvgPool2d((64, 4))          # keep a coarse time profile (4 bins)
        h = 2 * w * 4 + 1
        self.el = nn.Sequential(nn.Conv1d(h, 4 * w, 5, padding=2), nn.GELU(), nn.Dropout(drop),
                                nn.Conv1d(4 * w, 4 * w, 5, padding=2), nn.GELU(), nn.Dropout(drop),
                                nn.Conv1d(4 * w, 4 * w, 9, padding=4), nn.GELU())
        self.head = nn.Conv1d(4 * w, 1 if delay else 2, 1)
        if delay: nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.aux = nn.Conv1d(4 * w, nout_aux, 1)
        pos = torch.linspace(-1, 1, 64)[None, None]
        self.register_buffer("pos", pos)

    def forward(self, x, flip=False):
        B = x.shape[0]
        h = self.tpool(self.enc(x))                       # B, C, 64, 4
        h = h.permute(0, 1, 3, 2).reshape(B, -1, 64)
        pos = self.pos.expand(B, 1, 64) * (-1 if flip else 1)
        h = self.el(torch.cat([h, pos], 1))
        return self.head(h), self.aux(h)                   # (B,2,64), (B,4,64)


def zvec(out):
    """network (B,2,64) -> unit complex numbers (B,64)"""
    if out.shape[1] == 1: return torch.exp(1j * out[:, 0])
    z = torch.complex(out[:, 0], out[:, 1])
    return z / (z.abs() + 1e-6)


def coherence(z, target):
    """|mean exp(i(pred-target))| for each sample; z unit complex (B,64), target (B,64) radians"""
    return (z * torch.exp(-1j * target)).mean(1).abs()


# ------------------------------------------------------------------ inference API
_CACHE = {}


def load_models(path=HERE / "best.pt", device="cpu"):
    key = (str(path), device)
    if key not in _CACHE:
        ck = torch.load(path, map_location=device, weights_only=False)
        nets = []
        for sd in ck["states"]:
            net = PhaseNet(**ck["kw"]).to(device); net.load_state_dict(sd); net.eval(); nets.append(net)
        _CACHE[key] = (nets, ck)
    return _CACHE[key]


@torch.no_grad()
def predict_corr(echoes, path=HERE / "best.pt", tta=True):
    """unit complex correction relative to naive (64,), ensemble + mirror test-time augmentation"""
    nets, ck = load_models(path)
    x = torch.from_numpy(features(echoes, ck["pings"], ck.get("align", False)))[None]
    zs = []
    for net in nets:
        z = zvec(net(x)[0])[0]; zs.append(z)
        if tta:
            xf = torch.flip(x, [2])
            zf = torch.flip(zvec(net(xf)[0])[0], [0]); zs.append(zf)
    ref = zs[0]; acc = 0
    for z in zs:            # align common offsets before averaging
        acc = acc + z * torch.exp(-1j * torch.angle((z * ref.conj()).sum()))
    return acc.numpy() / len(zs)


def predict(echoes, path=HERE / "best.pt", alpha=None):
    """echoes dict -> 64 phases (radians). alpha: shrink toward naive (default: value chosen on validation)."""
    _, ck = load_models(path)
    a = ck.get("alpha", 1.0) if alpha is None else alpha
    z = predict_corr(echoes, path)
    z = z / (np.abs(z) + 1e-9)       # ensemble agreement could be used as confidence; keep simple
    zz = a * z + (1 - a) * np.exp(1j * np.angle(z.mean()))     # shrink toward a constant (= naive) correction
    return naive_phases() + np.angle(zz)
