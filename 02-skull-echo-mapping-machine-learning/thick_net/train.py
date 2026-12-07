"""Train thick_net ensemble.  ../.venv/bin/python thick_net/train.py --tag v1 --seeds 0,1,2 --epochs 200
Data: echo_lab/data/*.npz (proc + thick + ernie_fit for training; ernie_val + 1/7 of proc as validation)."""
import sys, time, argparse, json, zlib
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(HERE))
import prep
from model import Net, device, WDIR

DATA = LAB / "data"
SYN = HERE / "synth"
FC = HERE / "fcache"; FC.mkdir(exist_ok=True); WDIR.mkdir(exist_ok=True)
SH_MM = 1500 * prep.DT * prep.DS / 2 * 1e3        # mm of water gap per downsampled sample of time shift


def get(i):
    f = FC / f"{i.replace('/', '__')}.npz"
    src = (SYN.parent / f"{i}.npz") if "/" in i else ((SYN if i[0] == "s" else DATA) / f"{i}.npz")
    if f.exists() and f.stat().st_mtime >= src.stat().st_mtime:
        d = np.load(f); return d["x"], d["y"]
    d = np.load(src)
    ech = {}
    for k in prep.PINGS:
        e = np.asarray(d[f"echo_{k}"], np.float64)
        if e.shape[1] < prep.NT_E:           # gpu_synth files are decimated x2 (64 ns): band-limited resample back to 32 ns
            from scipy.signal import resample
            e = resample(e, 2 * e.shape[1], axis=1)[:, :prep.NT_E]
        ech[k] = e
    x = prep.features(ech); y = prep.rich_layers(d["g"])
    np.savez(f, x=x, y=y); return x, y


def split_ids():
    ids = sorted(p.stem for p in DATA.glob("*.npz") if ".tmp" not in p.name)
    ev = set(json.load(open(HERE / "val_ernie.json")))
    proc = [i for i in ids if i[0] == "p"]
    pv = [i for i in proc if zlib.crc32(i.encode()) % 7 == 0]
    tr = [i for i in proc if i not in pv] + [i for i in ids if i[0] == "e" and i not in ev]
    ve = [i for i in ids if i in ev]
    if USE_SYN:
        tr += sorted(p.stem for p in SYN.glob("s*.npz") if int(p.stem[1:]) >= 1000)
        for p in sorted((LAB / "synth_shared").glob("*/*.npz")):     # other agents' GPU skulls too
            if ".tmp" not in p.name: tr.append(f"../synth_shared/{p.parent.name}/{p.stem}")
    return tr, pv, ve


def load_set(ids):
    X, Y, ok = [], [], []
    for i in ids:
        try:
            x, y = get(i); X.append(x); Y.append(y); ok.append(i)
        except Exception as ex:
            print("skip", i, ex)
    return np.array(X), np.array(Y), ok


def augment(x, y, rng, noise=0.03, shift=12):
    x = x.copy(); y = y.copy()
    B = len(x)
    for b in range(B):
        if rng.random() < 0.5:
            x[b] = x[b][:, ::-1]; y[b] = y[b][::-1]; y[b][:, prep.SLOPE_IDX] *= -1
        lo = -int(max(0, (y[b][:, 0].min() - 0.6) / SH_MM)); s = rng.integers(max(lo, -shift), shift + 1)
        if s > 0:
            x[b][:, :, s:] = x[b][:, :, :-s].copy(); x[b][:, :, :s] = 0
        elif s < 0:
            x[b][:, :, :s] = x[b][:, :, -s:].copy(); x[b][:, :, s:] = 0
        y[b][:, 0] += s * SH_MM
        x[b] *= rng.uniform(0.85, 1.15, (x.shape[1], x.shape[2], 1))      # per element gain
        x[b] += rng.uniform(0, noise) * rng.standard_normal(x[b].shape)
    return x.astype(np.float32), y


def lossfn(p, y, mu, sd, thick_w):
    yn = (y - mu) / sd
    l = F.smooth_l1_loss(p, yn, reduction="none", beta=0.2)          # B x E x K
    tw = torch.tensor([1.0, 1.0, 2.0] + [0.3] * (l.shape[2] - 3), device=p.device)
    w = 1 + thick_w * torch.clamp(y[..., 2] - 8.0, min=0) / 4.0        # emphasise thick bone
    return (l * tw * w[..., None]).mean()


def evaluate(nets_states, X, Y, mu, sd, kw):
    from model import predict_feats
    nets = []
    for st in nets_states:
        n = Net(**kw); n.load_state_dict(st); n.eval(); nets.append((n, mu, sd))
    P = predict_feats(X, nets)
    return P


def mae(P, Y, k=2):
    return float(np.abs(P[..., k] - Y[..., k]).mean())


def train_one(Xtr, Ytr, wtr, Xv, Yv, seed, epochs, thick_w, kw, lr=2e-3, bs=12, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = device()
    mu = Ytr.reshape(-1, Ytr.shape[-1]).mean(0); sd = Ytr.reshape(-1, Ytr.shape[-1]).std(0) + 1e-3
    net = Net(**kw).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(Xtr) / bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev); sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)
    pr = wtr / wtr.sum(); t0 = time.time()
    for ep in range(epochs):
        net.train()
        nb = int(np.ceil(len(Xtr) / bs))
        for _ in range(nb):
            idx = rng.choice(len(Xtr), bs, p=pr)
            xb, yb = augment(Xtr[idx], Ytr[idx], rng)
            xb = torch.tensor(xb, device=dev); yb = torch.tensor(yb, dtype=torch.float32, device=dev)
            loss = lossfn(net(xb), yb, mu_t, sd_t, thick_w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % max(1, epochs // 6) == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                P = np.concatenate([net(torch.tensor(Xv[j:j + 16], device=dev)).cpu().numpy() for j in range(0, len(Xv), 16)]) * sd + mu
            msg = f"seed {seed} ep {ep+1} loss {loss.item():.4f} valMAE d2 {mae(P, Yv):.3f} d0 {mae(P, Yv, 0):.3f} ({time.time()-t0:.0f}s)"
            print(msg, flush=True)
    net = net.cpu().eval()
    return {k: v.detach().clone() for k, v in net.state_dict().items()}, mu, sd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1"); ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--thick_w", type=float, default=1.0)
    ap.add_argument("--ernie_w", type=float, default=2.0); ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--save", action="store_true"); ap.add_argument("--stem", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--syn", type=int, default=1); ap.add_argument("--syn_w", type=float, default=0.7)
    a = ap.parse_args()
    USE_SYN = bool(a.syn)
    tr, pv, ve = split_ids()
    Xtr, Ytr, tr = load_set(tr); Xp, Yp, pv = load_set(pv); Xe, Ye, ve = load_set(ve)
    print(f"train {len(tr)} (synth {sum(i[0] in 's.' for i in tr)}, ernie {sum(i[0]=='e' for i in tr)}, thick {sum(i[0]=='p' and int(i[1:])>=1000 for i in tr)}), proc-val {len(pv)}, ernie-val {len(ve)}", flush=True)
    wtr = np.array([a.ernie_w if i[0] == "e" else (a.syn_w if (i[0] in "s." ) else 1.0) for i in tr])
    Xv = np.concatenate([x for x in (Xp, Xe) if len(x)]); Yv = np.concatenate([y for y in (Yp, Ye) if len(y)])
    kw = dict(width=a.width, stem_stride=a.stem)
    if a.steps: a.epochs = max(1, int(round(a.steps / np.ceil(len(tr) / 12))))
    print("epochs", a.epochs, flush=True)
    states = []
    for s in map(int, a.seeds.split(",")):
        st, mu, sd = train_one(Xtr, Ytr, wtr, Xv, Yv, s, a.epochs, a.thick_w, kw)
        states.append(st)
        if a.save:
            torch.save(dict(state=st, mu=mu, sd=sd, kw=kw, tag=a.tag, train_ids=tr), WDIR / f"{a.tag}_s{s}.pt")
    P = evaluate(states, Xv, Yv, mu, sd, kw)
    Pp, Pe = P[:len(Xp)], P[len(Xp):]
    res = dict(tag=a.tag, args=vars(a), n_train=len(tr))
    if len(Xp): res.update(procval_d2=mae(Pp, Yp), procval_d0=mae(Pp, Yp, 0), procval_d1=mae(Pp, Yp, 1))
    thick = np.array([int(i[1:]) >= 1000 for i in pv])
    if thick.any(): res["thickval_d2"] = mae(Pp[thick], Yp[thick])
    if len(Xe):
        res.update(ernieval_d2=mae(Pe, Ye), ernieval_d0=mae(Pe, Ye, 0), ernieval_d1=mae(Pe, Ye, 1),
                   ernieval_bias=float((Pe[..., 2] - Ye[..., 2]).mean()))
    print("RESULT", json.dumps(res), flush=True)
    with open(HERE / "runs.jsonl", "a") as fh: fh.write(json.dumps(res) + "\n")
    np.savez(HERE / f"val_pred_{a.tag}.npz", P=P, Y=Yv, ids=np.array(pv + ve))
