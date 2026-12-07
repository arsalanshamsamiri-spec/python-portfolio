"""Echo -> per-element skull parameters (+ direct TR phases) network, trained on GPU-synthetic + k-Wave echoes.
./run.sh gpu_synth/train.py <tag> [--epochs N] [--kw_w W] [--no_kw] [--phase_w P] [--width C]
Data (read only): data/*.npz (k-Wave, ernie_fit + proc), gpu_synth/synth (mine: ernie-augmented + procedural),
thick_net/synth and phase_net/gdata (sibling agents' GPU echoes, same solver).
Validation: data ernie_val (k-Wave echoes, 13 slices) + held-out proc k-Wave files + 8 % of the synthetic skulls.
Saves gpu_synth/ck_<tag>.pt and gpu_synth/val_<tag>.npz (val predictions)."""
import sys, time, argparse, glob, zlib
from pathlib import Path
sys.path.insert(0, "gpu_synth"); sys.path.insert(0, "skull_model")
from common import *
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from core import elem_params

GS = HERE / "gpu_synth"; PCACHE_G = GS / "pcache"; PCACHE_G.mkdir(exist_ok=True)
PK = ["d_water", "d_soft", "d_peq", "d_diploe", "d_equiv"]
NAIVE = m.naive_phases()
NT2 = 856
DEV = "mps"
S0 = 0.003
KW_HOLD = {"p1001", "p3"}     # held-out procedural k-Wave files (validation)


def params_of(g256):
    p = elem_params(g256); return np.stack([p[k] for k in PK]).astype(np.float32)


def cached_params(key, gfun):
    f = PCACHE_G / f"{key}.npy"
    if f.exists(): return np.load(f)
    p = params_of(gfun()); np.save(f, p); return p


def ernie_zA(i):
    z, a = map(int, i[1:].split("_")); return z, a


def load_kwave(ids):
    X, P, PH, W, names = [], [], [], [], []
    for i in ids:
        d = load(i)
        X.append(np.stack([d["echo_pw1200"][:, ::2], d["echo_bb0"][:, ::2]]).astype(np.float16))
        g = (lambda: get_slice(*ernie_zA(i))) if i[0] == "e" else (lambda d=d: extend(d["g"]))
        P.append(cached_params(f"kw_{i}", g))
        PH.append(d["oracle"].astype(np.float32))
        h = HERE / f"fwi/cache/H_{slice_name(*ernie_zA(i))}.npy" if i[0] == "e" else None
        W.append(np.abs(np.load(h)).astype(np.float32) if h is not None and h.exists() else np.ones(64, np.float32))
        names.append(i)
    return dict(X=np.stack(X), P=np.stack(P), PH=np.stack(PH), W=np.stack(W), hasph=np.ones(len(ids), bool), names=names, kw=np.ones(len(ids), bool))


def _add(L, key, d, gfun):
    """append one synthetic skull from a dict-like npz with g, echo_pw1200, echo_bb0 (1712 or 856 samples), opt. params, oracle, H"""
    X, P, PH, W, HP, names = L
    e = [np.asarray(d[k]) for k in ("echo_pw1200", "echo_bb0")]
    e = [x[:, ::2] if x.shape[-1] > 1000 else x for x in e]
    X.append(np.stack(e).astype(np.float16))
    P.append(np.asarray(d["params"])[:len(PK)].astype(np.float32) if "params" in d and np.asarray(d["params"]).shape[0] >= len(PK) else cached_params(key, gfun))
    if "H" in d: PH.append(-np.angle(d["H"]).astype(np.float32)); W.append(np.abs(d["H"]).astype(np.float32)); HP.append(True)
    elif "oracle" in d: PH.append(np.asarray(d["oracle"], np.float32)); W.append(np.ones(64, np.float32)); HP.append(True)
    else: PH.append(np.zeros(64, np.float32)); W.append(np.ones(64, np.float32)); HP.append(False)
    names.append(key)


def load_synth():
    L = ([], [], [], [], [], [])
    files = {}
    for f in sorted(glob.glob(str(HERE / "thick_net/synth/s*.npz"))): files[("thick_net", Path(f).stem)] = Path(f)
    for f in sorted(glob.glob(str(HERE / "phase_net/gdata/g*.npz"))): files[("phase_net", Path(f).stem)] = Path(f)
    shared = HERE / "synth_shared"
    if shared.exists():
        for dd in shared.iterdir():
            if dd.is_dir():
                for f in sorted(dd.glob("*.npz")):
                    if ".tmp" not in f.name: files[(dd.name, f.stem)] = f     # shared copy wins (same id)
    for (ag, st), f in sorted(files.items()):
        try: d = dict(np.load(f)); g = d["g"]
        except Exception: continue
        gfun = (lambda g=g: extend(g)) if g.shape[0] < NX else (lambda g=g: g)
        if ag == "phase_net" and st.startswith("ge"):
            z, a_ = map(int, st[2:].split("_")); gp = HERE / f"phase_net/gslices/z{z:03d}_a{a_:+04d}.npy"
            if gp.exists(): gfun = lambda gp=gp: np.load(gp)
        if ag != "gpu_synth": d.pop("params", None)          # other agents' param layouts differ: recompute (cached)
        _add(L, f"{ag}_{st}", d, gfun)
    X, P, PH, W, HP, names = L
    n = len(X)
    return dict(X=np.stack(X), P=np.stack(P), PH=np.stack(PH), W=np.stack(W), hasph=np.array(HP), names=names, kw=np.zeros(n, bool))


def cat(a, b):
    return {k: (a[k] + b[k] if isinstance(a[k], list) else np.concatenate([a[k], b[k]])) for k in a}


def sub(D, idx):
    return {k: ([D[k][i] for i in idx] if isinstance(D[k], list) else D[k][idx]) for k in D}


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, C=32, F_=192, drop=0.0):
        super().__init__()
        L = []; ci = 2
        for co, st in ((C, 2), (C, 2), (2 * C, 2), (2 * C, 2), (3 * C, 2), (3 * C, 2)):
            L += [nn.Conv2d(ci, co, (3, 7), (1, st), (1, 3)), nn.BatchNorm2d(co), nn.GELU()]; ci = co
        self.enc = nn.Sequential(*L)                         # (B, 3C, 64, 14)
        self.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * C * 14, F_), nn.GELU(), nn.Dropout(drop))
        self.el = nn.ModuleList([nn.Sequential(nn.Conv1d(F_, F_, 5, padding=2 * d, dilation=d), nn.GELU(), nn.Dropout(drop)) for d in (1, 2, 4, 1)])
        self.head_p = nn.Conv1d(F_, len(PK), 1)
        self.head_ph = nn.Conv1d(F_, 2, 1)

    def forward(self, x):
        h = self.enc(x)                                       # B, C, 64, T
        B, C, E, T_ = h.shape
        h = self.fc(h.permute(0, 2, 1, 3).reshape(B, E, C * T_)).transpose(1, 2)   # B, F, 64
        for l in self.el: h = h + l(h)
        p = self.head_p(h) * 5.0 + torch.tensor([6.0, 4.0, 6.0, 1.0, 7.0], device=h.device)[None, :, None]
        z = self.head_ph(h); ph = torch.atan2(z[:, 1], z[:, 0])   # residual vs naive phases
        return p, ph


def prep(x, gain=None, noise=0.0, shift=0):
    x = x.float()
    if gain is not None: x = x * gain
    if noise: x = x + noise * torch.randn_like(x)
    if shift: x = torch.roll(x, shift, -1)
    return torch.asinh(x / S0) / 5.0


def phase_loss(ph_res, PH, W):
    """1 - focusing efficiency (global phase free). ph_res: predicted residual vs naive; PH: oracle TR phases"""
    d = ph_res + torch.tensor(NAIVE, dtype=torch.float32, device=ph_res.device)[None] - PH
    z = (W * torch.cos(d)).sum(-1), (W * torch.sin(d)).sum(-1)
    return 1 - torch.sqrt(z[0] ** 2 + z[1] ** 2 + 1e-9) / W.sum(-1)


def predict(net, X, bs=32):
    net.eval(); P, PH = [], []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            x = prep(torch.tensor(X[k:k + bs], device=DEV))
            p, ph = net(x); P.append(p.cpu().numpy()); PH.append(ph.cpu().numpy() + NAIVE[None])
    return np.concatenate(P), np.concatenate(PH)


def eff(H, ph):
    return np.abs((H * np.exp(1j * ph)).sum(-1)) / np.abs(H).sum(-1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--kw_w", type=float, default=4.0)
    ap.add_argument("--no_kw", action="store_true"); ap.add_argument("--no_synth", action="store_true"); ap.add_argument("--phase_w", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--init", default=""); ap.add_argument("--noise", type=float, default=0.002); ap.add_argument("--drop", type=float, default=0.0); ap.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    t0 = time.time()
    VAL_E = data_ids("ernie_val"); KW = [i for i in data_ids("all")]
    kwtr = [i for i in KW if i not in KW_HOLD]; kwho = [i for i in KW if i in KW_HOLD]
    Dv = load_kwave(VAL_E + kwho)
    parts = []
    if not a.no_kw: parts.append(load_kwave(kwtr))
    S = load_synth() if not a.no_synth else None
    if S is not None:
        ho = np.array([zlib.crc32(n.encode()) % 100 < 8 for n in S["names"]])
        Sv = sub(S, np.nonzero(ho)[0]); parts.append(sub(S, np.nonzero(~ho)[0]))
    D = parts[0]
    for p_ in parts[1:]: D = cat(D, p_)
    print(f"train {len(D['names'])} (k-Wave {D['kw'].sum()}), val ernie {len(VAL_E)}, synth-val {len(Sv['names']) if S else 0}, load {time.time()-t0:.0f}s", flush=True)
    wsamp = np.where(D["kw"], a.kw_w, 1.0); wsamp /= wsamp.sum()
    net = Net(a.width, drop=a.drop).to(DEV)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=DEV))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
    nb = max(1, len(D["names"]) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb)
    pw = torch.tensor([1.0, 1.0, 2.0, 0.5, 0.5], device=DEV)[None, :, None]
    Xt = torch.tensor(D["X"]); Pt = torch.tensor(D["P"]); PHt = torch.tensor(D["PH"]); Wt = torch.tensor(D["W"]); HPt = torch.tensor(D["hasph"])
    best = -1; swa = None; nswa = 0; swa_from = int(a.epochs * 0.6); hist = []
    for ep in range(a.epochs):
        net.train(); tl = []
        for _ in range(nb):
            idx = torch.tensor(rng.choice(len(wsamp), a.bs, p=wsamp))
            x = Xt[idx].to(DEV)
            gain = torch.exp(0.25 * torch.randn(a.bs, 2, 1, 1, device=DEV))
            x = prep(x, gain, a.noise * float(rng.uniform(0, 1)), int(rng.integers(-2, 3)))
            if rng.random() < 0.5:     # mirror the array (left-right): flip elements; labels flip too
                x = x.flip(2); flip = True
            else: flip = False
            p, ph = net(x)
            P = Pt[idx].to(DEV); PH = PHt[idx].to(DEV); W = Wt[idx].to(DEV); hp = HPt[idx].to(DEV)
            if flip: P = P.flip(-1); PH = PH.flip(-1); W = W.flip(-1)
            lp = ((p - P).abs() * pw).mean()
            # flipped naive phases are symmetric, so the residual target flips consistently
            lph = (phase_loss(ph, PH, W) * hp).sum() / hp.sum().clamp(min=1)
            loss = lp + a.phase_w * lph
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl.append([lp.item(), lph.item()])
        Pv, PHv = predict(net, Dv["X"])
        mae = np.abs(Pv - Dv["P"]).mean(-1)                  # (N, 5)
        ne = len(VAL_E)
        Hv = np.stack([np.load(HERE / f"fwi/cache/H_{slice_name(*ernie_zA(i))}.npy") for i in VAL_E])
        e_ph = eff(Hv, PHv[:ne]); e_nv = eff(Hv, np.tile(NAIVE, (ne, 1)))
        msg = f"ep {ep} loss {np.mean(tl, 0).round(3)} | VALernie MAE w/s/peq {mae[:ne, :3].mean(0).round(2)} | direct-phase eff {e_ph.mean():.3f} (naive {e_nv.mean():.3f}) | procHO peq {mae[ne:, 2].mean():.2f}"
        if S is not None and len(Sv["names"]):
            Ps, _ = predict(net, Sv["X"]); msg += f" | synthval peq {np.abs(Ps - Sv['P'])[:, 2].mean():.2f}"
        print(msg, f"{time.time()-t0:.0f}s", flush=True)
        hist.append(dict(ep=ep, eff=float(e_ph.mean()), mae=mae[:ne, :3].mean(0).tolist()))
        if e_ph.mean() > best:
            best = e_ph.mean(); torch.save(net.state_dict(), GS / f"ck_{a.tag}_bestd.pt")
        if ep >= swa_from:      # weight average of the last 40 % of epochs (BN stats averaged too)
            sd = {k: v.detach().float().clone() for k, v in net.state_dict().items()}
            if swa is None: swa = sd
            else:
                for k in swa: swa[k] += sd[k]
            nswa += 1
    import json; json.dump(hist, open(GS / f"hist_{a.tag}.json", "w"))
    last = {k: v.clone() for k, v in net.state_dict().items()}
    torch.save(last, GS / f"ck_{a.tag}_last.pt")
    ref = net.state_dict()
    net.load_state_dict({k: (swa[k] / nswa).to(ref[k].dtype) for k in swa})
    Pv, PHv = predict(net, Dv["X"]); e_sw = eff(Hv, PHv[:ne]).mean(); mae = np.abs(Pv - Dv["P"]).mean(-1)
    print(f"SWA({nswa}) VALernie MAE w/s/peq {mae[:ne, :3].mean(0).round(2)} | direct-phase eff {e_sw:.3f} | best single-epoch eff {best:.3f}", flush=True)
    torch.save(net.state_dict(), GS / f"ck_{a.tag}.pt")
    np.savez(GS / f"val_{a.tag}.npz", P=Pv, PH=PHv, names=np.array(Dv["names"]), Ptrue=Dv["P"])
