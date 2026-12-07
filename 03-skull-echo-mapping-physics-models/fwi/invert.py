"""FWI of a 5-curve layered skull from the bb0 array echoes (coarse 0.6 mm GPU solver, low-passed data).
Usage: ./run.sh fwi/invert.py val|test [tag]"""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, "fwi")
from common import *
from scipy.signal import hilbert
from scipy import ndimage
from fwdc import EchoC, coarsen
from model import Curves, NK, KNOTS, LAYERS
import tr

DEV = "mps"
FC = float(__import__("os").environ.get("FC", 0.7e6))      # low-pass corner (Hz)
TAU = float(__import__("os").environ.get("TAU", 80e-9))    # coarse-vs-kWave static time shift (calibrated on training skulls)
ITERS = int(__import__("os").environ.get("ITERS", 45))
ENV_ITERS = int(__import__("os").environ.get("ENV_ITERS", 20))
F = 2
NC = int(__import__("os").environ.get("NC", 3))
E = EchoC(F, DEV); M = Curves(DEV, NC)
DTC = DT * F; NTC = E.nt
tt = torch.arange(NTC, device=DEV, dtype=torch.float32) * DTC
TW = (1 + tt / 15e-6)[None, None]                          # time gain: later (inner-table) echoes count more
frq = torch.fft.rfftfreq(2 * NTC, DTC).to(DEV)
LPF = torch.exp(-(frq / FC) ** 4)
SHF = torch.exp(-2j * np.pi * frq * TAU).to(torch.complex64)


def lp_t(x, shift=False):
    X = torch.fft.rfft(x, 2 * NTC, dim=-1) * LPF
    if shift: X = X * SHF
    return torch.fft.irfft(X, 2 * NTC, dim=-1)[..., :NTC]


def prep_data(echo):
    """k-Wave echo (64 x 1712 at DT) -> low-passed, decimated (64 x NTC)"""
    n = echo.shape[1]; fr = np.fft.rfftfreq(2 * n, DT)
    x = np.fft.irfft(np.fft.rfft(echo, 2 * n, axis=1) * np.exp(-(fr / FC) ** 4), 2 * n, axis=1)[:, :n]
    return x[:, ::F][:, :NTC]


with torch.no_grad():
    sh = (1, NXC, NY); w = m.ASSUMED["water"]
    WREF = E.raw(*[coarsen(torch.full(sh, float(v), device=DEV), F) for v in w], "bb0")


def predict(theta, grad=True):
    c, rho, a = [coarsen(x, F) for x in M.medium(theta)]
    return lp_t(E.raw(c, rho, a, "bb0", seg=16) - WREF, shift=True)


def env(P):
    n = P.shape[-1]; h = torch.zeros(n, device=P.device); h[0] = 1; h[1:n // 2] = 2; h[n // 2] = 1
    return torch.abs(torch.fft.ifft(torch.fft.fft(P, dim=-1) * h, dim=-1))


def loss_env(P, D):
    return loss_fn(env(P), env(D))


def loss_fn(P, D):
    P, D = P * TW, D * TW
    num = (P * D).sum((1, 2)); return 1 - num ** 2 / ((P * P).sum((1, 2)) * (D * D).sum((1, 2)) + 1e-30)


# ---------------------------------------------------------------- initial picks from the envelope
def picks(echo):
    """per element: (t_skin, t_bone) in seconds from the full-band bb0 echo envelope"""
    env = np.abs(hilbert(echo, axis=1)); env = ndimage.uniform_filter1d(env, 5, axis=1)
    out = []
    for e in env:
        mx = e.max(); jb = int(np.argmax(e > 0.5 * mx))
        while jb + 1 < len(e) and e[jb + 1] >= e[jb]: jb += 1
        js = int(np.argmax(e > 0.08 * mx)); js = min(js, jb)
        out.append((js * DT, jb * DT))
    return np.array(out)


def calib_picks(ids):
    """linear map pick time -> depth (mm) fitted on training skulls (skin and outer bone surface)"""
    T, Z = [], []
    for i in ids:
        d = load(i); p = picks(d["echo_bb0"]); t = d["truth"]
        T.append(p); Z.append(np.stack([t[:, 0], t[:, 0] + t[:, 1]], 1))
    T, Z = np.concatenate(T), np.concatenate(Z)
    cs = [np.polyfit(T[:, k], Z[:, k], 1) for k in range(2)]
    for k in range(2):
        r = np.polyval(cs[k], T[:, k]) - Z[:, k]; print(["skin", "bone"][k], "pick calib MAE mm %.2f" % np.median(np.abs(r)))
    return cs


def knots_from(v64):
    """per-element values (64) -> knot values by least squares through the interpolation matrix"""
    W = M.W.cpu().numpy()[m.ELEM_COLS]                       # (64, NK)
    return np.linalg.lstsq(W.T @ W + 0.05 * np.eye(NK), W.T @ v64, rcond=None)[0]


def init_theta(echo, cs, bone_mm):
    p = picks(echo)
    zs = ndimage.median_filter(np.polyval(cs[0], p[:, 0]), 7, mode="nearest")
    zb = ndimage.median_filter(np.polyval(cs[1], p[:, 1]), 7, mode="nearest")
    zs = np.minimum(zs, zb - 1.0)
    th = np.zeros((NC, NK))
    th[0] = knots_from(zs); th[1] = knots_from(zb - zs)
    if NC == 5: th[2] = 0.25 * bone_mm; th[3] = 0.5 * bone_mm; th[4] = 0.25 * bone_mm
    else: th[2] = bone_mm
    return th


def est64(theta):
    return M.layers64(theta, m.ELEM_COLS)


def full_medium(theta):
    """256-row focusing grid: inverted layers, brain below"""
    with torch.no_grad():
        return M.medium(theta, nx=NX)


# ---------------------------------------------------------------- main
def run(kind, tag):
    if kind == "val":
        sl = [(z, a) for z, a in val_ernie() if (DATA / f"e{z}_{a}.npz").exists()]
        D = [load(f"e{z}_{a}")["echo_bb0"] for z, a in sl]
    elif kind == "calibval":       # training ernie slices (for the thickness calibration) + validation slices not done yet
        done = set(np.load("fwi/inv_valA.npz", allow_pickle=True)["names"]) if os.path.exists("fwi/inv_valA.npz") else set()
        ids = data_ids("ernie_fit")[::2] + [f"e{z}_{a}" for z, a in val_ernie() if slice_name(z, a) not in done and (DATA / f"e{z}_{a}.npz").exists()]
        sl = [tuple(int(x) for x in i[1:].split("_")) for i in ids]
        D = [load(i)["echo_bb0"] for i in ids]
    else:
        sl = list(TEST); D = [test_echoes(z, a, "bb0") for z, a in sl]
    names = [slice_name(z, a) for z, a in sl]; B = len(sl)
    print(kind, B, "slices", names, flush=True)
    cal_ids = data_ids("proc")[:40] + data_ids("ernie_fit")[:20]
    cs = calib_picks(cal_ids)
    Dt = torch.tensor(np.stack([prep_data(d) for d in D]), dtype=torch.float32, device=DEV)

    # 1) global search over the total bone thickness (forward only)
    cands = [3.0, 5.0, 7.0, 9.5, 12.5]
    L = np.zeros((B, len(cands))); TH = {}
    for j, bm in enumerate(cands):
        th = torch.tensor(np.stack([init_theta(d, cs, bm) for d in D]), dtype=torch.float32, device=DEV)
        with torch.no_grad():
            L[:, j] = loss_env(predict(th), Dt).cpu().numpy()
        TH[j] = th; print("init bone", bm, np.round(L[:, j], 3), flush=True)
    jbest = L.argmin(1)
    theta = torch.stack([TH[j][b] for b, j in enumerate(jbest)]).clone().requires_grad_(True)
    theta0 = theta.detach().clone()

    # 2) gradient descent
    opt = torch.optim.Adam([theta], lr=0.25)
    sched = None
    hist = []
    for it in range(ITERS):
        t0 = time.time(); opt.zero_grad()
        lf = loss_env if it < ENV_ITERS else loss_fn
        if it == ENV_ITERS:
            for gq in opt.param_groups: gq["lr"] = 0.12
        l = lf(predict(theta), Dt); l.sum().backward()
        opt.step()
        with torch.no_grad():
            theta[:, 1:] = theta[:, 1:].clamp(0.2, 20)
        hist.append(l.detach().cpu().numpy()); print(it, "loss", np.round(hist[-1], 3), "%.0f s" % (time.time() - t0), flush=True)
        np.savez(f"fwi/state_{kind}{tag}.npz", theta=theta.detach().cpu().numpy(), theta0=theta0.cpu().numpy(), names=names, hist=np.array(hist))
    return sl, names, theta.detach(), theta0, np.array(hist)


if __name__ == "__main__":
    kind = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else ""
    sl, names, theta, theta0, hist = run(kind, tag)
    np.savez(f"fwi/inv_{kind}{tag}.npz", theta=theta.cpu().numpy(), theta0=theta0.cpu().numpy(), names=names, hist=hist,
             est=est64(theta), est0=est64(theta0))
    print("saved", flush=True)


def truth_curves(g):
    """per-column (all 256 cols) true boundaries -> (5, NY) [z_skin, t_scalp, t_out, t_dip, t_in] in mm"""
    out = np.zeros((5, NY))
    for c in range(NY):
        col = g[AR:, c]; first = np.argmax(col > 0); isb = np.isin(col, BONE)
        if not isb.any(): out[:, c] = np.nan; continue
        fb = np.argmax(isb); run_ = isb[fb:]; end = np.argmax(~run_) if (~run_).any() else len(run_)
        seg = col[fb:fb + end]; sp = np.nonzero(seg == 8)[0]
        if len(sp): to, td = sp[0], sp[-1] - sp[0] + 1
        else: to, td = end / 2, 0
        out[:, c] = np.array([first, fb - first, to, td, end - to - td]) * 0.3
    return out


def theta_from_truth(g):
    tc = truth_curves(g); W = M.W.cpu().numpy(); ok = ~np.isnan(tc[0])
    if NC == 3:
        tl = np.array([m.true_layers(g[:, :]) [0]]) if False else None
        eq = equiv_cols(g); tc = np.stack([tc[0], tc[1], eq])
    cols = np.nonzero(ok & (np.abs(m.Y_MM) < 28))[0]
    A = W[cols]
    return np.stack([np.linalg.lstsq(A.T @ A + 0.01 * np.eye(NK), A.T @ tc[k, cols], rcond=None)[0] for k in range(NC)])


def equiv_cols(g):
    out = np.full(NY, np.nan)
    for c in range(NY):
        col = g[AR:, c]; isb = np.isin(col, BONE)
        if not isb.any(): continue
        fb = np.argmax(isb); run_ = isb[fb:]; end = np.argmax(~run_) if (~run_).any() else len(run_)
        out[c] = 2800 * (0.3 / np.array([m.PROPS[k][0] for k in col[fb:fb + end]])).sum()
    return out
