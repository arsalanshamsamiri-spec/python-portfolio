"""Train phase-net ensembles.  ../.venv/bin/python phase_net/train.py <tag> [--pings pw1200,bb0] [--align] [--epochs 150]
   [--seeds 3] [--w 32] [--final]   (--final: also train on the random-skull holdout; ernie_val is never trained on)
Writes phase_net/ck_<tag>.pt and appends validation numbers to phase_net/val_log.csv"""
import sys, time, argparse, csv, zlib
from pathlib import Path
import numpy as np
import torch as _t; _t.set_num_threads(1)
import torch
HERE = Path(__file__).resolve().parent; LAB = HERE.parent
sys.path.insert(0, str(LAB))
from phase_net.model import PhaseNet, features, naive_phases, zvec, coherence

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--pings", default="pw1200,bb0"); ap.add_argument("--align", action="store_true")
ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--w", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--noise", type=float, default=0.03); ap.add_argument("--grad_w", type=float, default=0.5)
ap.add_argument("--aux_w", type=float, default=0.3); ap.add_argument("--ernie_w", type=float, default=3.0)
ap.add_argument("--final", action="store_true"); ap.add_argument("--no_mirror", action="store_true")
ap.add_argument("--max_files", type=int, default=100000); ap.add_argument("--snap", default=""); ap.add_argument("--gdata", default=""); ap.add_argument("--g_w", type=float, default=1.0); ap.add_argument("--amp", action="store_true"); ap.add_argument("--delay", action="store_true")
A = ap.parse_args()
PINGS = tuple(A.pings.split(","))
DATA = LAB / "data"; FC = HERE / "feat_cache"; FC.mkdir(exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
NAIVE = naive_phases()


def val_ids():
    import importlib.util
    # replicate common.val_ernie ids without importing k-Wave heavy stuff: use cached slices via common
    import common as C
    return {f"e{z}_{a}" for z, a in C.val_ernie()}


def is_proc_holdout(i):
    return i[0] == "p" and zlib.crc32(i.encode()) % 7 == 0


def get(i):
    tag = "_".join(PINGS) + ("_al" if A.align else "")
    f = FC / f"{i}__{tag}.npz"
    if f.exists():
        d = np.load(f); return d["x"], d["t"], d["y"], d["amp"]
    SH = LAB / "synth_shared"
    src = (SH / "phase_net" / f"{i}.npz") if i.startswith("g") else (SH / "thick_net" / f"{i[2:]}.npz") if i.startswith("x_") else (DATA / f"{i}.npz")
    d = np.load(src)
    if not all(f"echo_{k}" in d for k in PINGS): return None
    x = features({k: d[f"echo_{k}"] for k in PINGS}, PINGS, A.align)
    t = np.angle(np.exp(1j * (d["oracle"] - NAIVE))).astype(np.float32)
    if "truth" in d: y = d["truth"].astype(np.float32)
    else:
        import common as C; y = C.m.true_layers(C.extend(d["g"][:160])).astype(np.float32)
    amp = (np.abs(d["H"]) / np.abs(d["H"]).mean()).astype(np.float32) if "H" in d else np.ones(64, np.float32)
    np.savez(f, x=x, t=t, y=y, amp=amp); return x, t, y, amp


def main():
    t0 = time.time()
    ev = val_ids()
    ids = sorted(p.stem for p in DATA.glob("*.npz") if ".tmp" not in p.name)[:A.max_files]
    if A.snap:
        sf = HERE / f"snap_{A.snap}.txt"
        if sf.exists(): ids = sf.read_text().split()
        else: sf.write_text("\n".join(ids))
    if A.gdata:
        pre = tuple(k for k in A.gdata.split(",") if k != "x")
        gids = sorted(p.stem for p in (LAB / "synth_shared" / "phase_net").glob("*.npz") if pre and p.stem.startswith(pre))
        if "x" in A.gdata.split(","):
            gids += sorted("x_" + p.stem for p in (LAB / "synth_shared" / "thick_net").glob("*.npz") if "tmp" not in p.name)
        if A.snap:
            gf = HERE / f"snapg_{A.snap}.txt"
            if gf.exists(): gids = gf.read_text().split()
            else: gf.write_text("\n".join(gids))
        ids = ids + gids
    tr, vp, ve = [], [], []
    for i in ids:
        r = get(i)
        if r is None: continue
        if i in ev: ve.append((i, r))
        elif is_proc_holdout(i) and not A.final: vp.append((i, r))
        elif is_proc_holdout(i) and A.final: tr.append((i, r)); vp.append((i, r))
        else: tr.append((i, r))
    print(f"train {len(tr)} (ernie {sum(i[0]=='e' for i,_ in tr)})  val-proc {len(vp)}  val-ernie {len(ve)}  [{time.time()-t0:.0f}s]", flush=True)
    X = torch.tensor(np.stack([r[0] for _, r in tr])); T = torch.tensor(np.stack([r[1] for _, r in tr]))
    Y = np.stack([r[2] for _, r in tr]); ym, ys = Y.mean((0, 1)), Y.std((0, 1)) + 1e-6
    Y = torch.tensor((Y - ym) / ys).permute(0, 2, 1)
    W = torch.tensor([A.ernie_w if i[0] == "e" else (A.g_w if i[0] in "gx" else 1.0) for i, _ in tr])
    AMP = torch.tensor(np.stack([r[3] for _, r in tr])) if A.amp else torch.ones(len(tr), 64)
    swap = None
    if "bbm12" in PINGS and "bbp12" in PINGS:
        swap = list(range(X.shape[1])); a, b = PINGS.index("bbm12"), PINGS.index("bbp12"); swap[a], swap[b] = b, a
    kw = dict(cin=X.shape[1], w=A.w, drop=A.drop, delay=A.delay)
    states = []
    for seed in range(A.seeds):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        net = PhaseNet(**kw).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=A.wd)
        bs = 16; nb = max(1, int(np.ceil(len(tr) / bs))); sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=A.epochs * nb)
        for ep in range(A.epochs):
            net.train(); perm = torch.randperm(len(tr)); tot = 0
            for b in range(nb):
                idx = perm[b * bs:(b + 1) * bs]
                x, t, y, w, am = X[idx].clone(), T[idx].clone(), Y[idx].clone(), W[idx], AMP[idx].clone()
                if not A.no_mirror:
                    fl = torch.rand(len(idx)) < 0.5
                    if fl.any():
                        xf = torch.flip(x[fl], [2])
                        if swap: xf = xf[:, swap]
                        x[fl] = xf; t[fl] = torch.flip(t[fl], [1]); y[fl] = torch.flip(y[fl], [2]); am[fl] = torch.flip(am[fl], [1])
                if A.noise:
                    x = x + torch.rand(len(idx), 1, 1, 1) * A.noise * torch.randn_like(x)
                x, t, y, w, am = x.to(dev), t.to(dev), y.to(dev), w.to(dev), am.to(dev)
                out, aux = net(x)
                z = zvec(out)
                l_coh = 1 - (am * z * torch.exp(-1j * t)).sum(1).abs() / am.sum(1)
                dz = z[:, 1:] * z[:, :-1].conj(); dt = t[:, 1:] - t[:, :-1]
                l_grad = 1 - (dz * torch.exp(-1j * dt)).real.mean(1)
                l_aux = ((aux - y) ** 2).mean((1, 2))
                loss = ((l_coh + A.grad_w * l_grad + A.aux_w * l_aux) * w).sum() / w.sum()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
            if ep % 25 == 0 or ep == A.epochs - 1:
                print(f"seed {seed} ep {ep} loss {tot/nb:.4f}  {evaluate([net], vp, ve)}  [{time.time()-t0:.0f}s]", flush=True)
        states.append({k: v.cpu() for k, v in net.state_dict().items()})
        net.cpu()
    nets = []
    for sd in states:
        n = PhaseNet(**kw); n.load_state_dict(sd); n.eval(); nets.append(n)
    res = evaluate(nets, vp, ve, full=True)
    print("ENSEMBLE", res, flush=True)
    torch.save(dict(states=states, kw=kw, pings=PINGS, align=A.align, args=vars(A), val=res), HERE / f"ck_{A.tag}.pt")
    new = not (HERE / "val_log.csv").exists()
    with open(HERE / "val_log.csv", "a", newline="") as fh:
        wr = csv.writer(fh)
        if new: wr.writerow(["tag", "args", "n_train", "proc_coh_naive", "proc_coh_pred", "ernie_coh_naive", "ernie_coh_pred", "ernie_rms_deg_naive", "ernie_rms_deg_pred"])
        wr.writerow([A.tag, " ".join(sys.argv[2:]), len(tr), *[res[k] for k in ("pc_n", "pc_p", "ec_n", "ec_p", "er_n", "er_p")]])


@torch.no_grad()
def ens_predict(nets, x):
    """x (B,C,64,T) cpu tensor -> unit complex (B,64): ensemble + mirror TTA, offsets aligned"""
    zs = []
    for n in nets:
        n = n.cpu().eval()
        zs.append(zvec(n(x)[0]))
        zs.append(torch.flip(zvec(n(torch.flip(x, [2]))[0]), [1]))
    ref = zs[0]; acc = 0
    for z in zs:
        acc = acc + z * torch.exp(-1j * torch.angle((z * ref.conj()).sum(1, keepdim=True)))
    acc = acc / len(zs)
    return acc / (acc.abs() + 1e-9)


def rms_deg(z, t):
    d = torch.angle(z * torch.exp(-1j * t)); d = torch.angle(torch.exp(1j * d) * torch.exp(-1j * torch.angle(torch.exp(1j * d).mean(1, keepdim=True))))
    return torch.rad2deg(torch.sqrt((d ** 2).mean(1)))


def evaluate(nets, vp, ve, full=False):
    res = {}
    for key, S in (("p", vp), ("e", ve)):
        if not S: res[f"{key}c_n"] = res[f"{key}c_p"] = res[f"{key}r_n"] = res[f"{key}r_p"] = float("nan"); continue
        x = torch.tensor(np.stack([r[0] for _, r in S])); t = torch.tensor(np.stack([r[1] for _, r in S]))
        if full: z = ens_predict(nets, x)
        else:
            n = nets[0]; was = next(n.parameters()).device; n.eval()
            with torch.no_grad(): z = zvec(n(x.to(was))[0]).cpu()
            n.train()
        one = torch.ones_like(z)
        res[f"{key}c_n"] = round(coherence(one, t).mean().item(), 3); res[f"{key}c_p"] = round(coherence(z, t).mean().item(), 3)
        res[f"{key}r_n"] = round(rms_deg(one, t).mean().item(), 1); res[f"{key}r_p"] = round(rms_deg(z, t).mean().item(), 1)
        if full and key == "e":
            res["per_ernie"] = {i: (round(coherence(one[k:k+1], t[k:k+1]).item(), 3), round(coherence(z[k:k+1], t[k:k+1]).item(), 3)) for k, (i, _) in enumerate(S)}
    return res


if __name__ == "__main__":
    main()
