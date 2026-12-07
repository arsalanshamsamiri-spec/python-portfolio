"""thick_net model: 2D CNN over (element x time) of both deconvolved pings -> per-element skull layers.

    from thick_net.model import predict
    est = predict({"pw1200": echo64xT, "bb0": echo64xT})   # (64, K) in mm (see prep.TARGETS)
    est[:, :3] -> (d0 water gap, d1 soft, d2 travel-time-equivalent bone) for common.layered_phases
"""
import sys, glob, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep

WDIR = HERE / "weights"


class Res2d(nn.Module):
    """separable residual block: time conv (1,kt) then element conv (3,1)"""
    def __init__(self, ci, co, kt=7):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, (1, kt), padding=(0, kt // 2)); self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, (3, 1), padding=(1, 0)); self.b2 = nn.BatchNorm2d(co)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.gelu(h + self.sk(x))


class Res1d(nn.Module):
    def __init__(self, c, k=5, d=1, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, k, padding=d * (k // 2), dilation=d); self.b1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 1); self.dr = nn.Dropout(drop)

    def forward(self, x):
        return x + self.c2(self.dr(F.gelu(self.b1(self.c1(x)))))


class Net(nn.Module):
    def __init__(self, cin=2, k_out=len(prep.TARGETS), chans=(24, 32, 48, 64), nt=prep.NTD, width=256, stem_stride=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, chans[0], (1, 4 * stem_stride + 1), stride=(1, stem_stride), padding=(0, 2 * stem_stride)), nn.BatchNorm2d(chans[0]), nn.GELU())
        layers = []; ci = chans[0]
        for co in chans:
            layers += [Res2d(ci, co), nn.AvgPool2d((1, 2))]; ci = co
        self.enc = nn.Sequential(*layers)
        tt = nt // stem_stride // 2 ** len(chans)
        self.proj = nn.Sequential(nn.Conv1d(ci * tt, width, 1), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(0.2))
        self.mix = nn.Sequential(Res1d(width, 5, 1), Res1d(width, 5, 2), Res1d(width, 3, 1))
        self.out = nn.Conv1d(width, k_out, 1)

    def forward(self, x):                 # x: B x C x 64 x T
        h = self.enc(self.stem(x))        # B x c x 64 x t
        B, c, E, t = h.shape
        h = h.permute(0, 1, 3, 2).reshape(B, c * t, E)
        return self.out(self.mix(self.proj(h))).transpose(1, 2)   # B x 64 x K (normalised units)


def device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


_ENS = None


def load_ensemble(pattern="*.pt"):
    global _ENS
    nets = []
    for f in sorted(glob.glob(str(WDIR / pattern))):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        net = Net(**ck.get("kw", {})); net.load_state_dict(ck["state"]); net.eval()
        nets.append((net, np.asarray(ck["mu"]), np.asarray(ck["sd"])))
    _ENS = nets
    return nets


@torch.no_grad()
def predict_feats(X, nets=None, tta=True):
    """X: (N, C, 64, T) features -> (N, 64, K) mm. Ensemble mean with mirror test-time augmentation."""
    nets = nets or _ENS or load_ensemble()
    X = torch.as_tensor(np.asarray(X, np.float32))
    outs = []
    for net, mu, sd in nets:
        p = net(X).numpy()
        if tta:
            pf = net(torch.flip(X, [2])).numpy()[:, ::-1]
            pf = pf.copy(); pf[..., prep.SLOPE_IDX] *= -1          # slopes change sign when mirrored
            p = 0.5 * (p + pf)
        outs.append(p * sd + mu)
    return np.mean(outs, 0)


def predict(echoes, nets=None):
    """echoes: dict with 'pw1200' and 'bb0' (64 x 1712 water-subtracted echoes). Returns (64, K) estimates in mm."""
    X = prep.features(echoes)[None]
    est = predict_feats(X, nets)[0]
    est[:, :3] = np.clip(est[:, :3], [0.3, 0.3, 1.0], None)
    return est
