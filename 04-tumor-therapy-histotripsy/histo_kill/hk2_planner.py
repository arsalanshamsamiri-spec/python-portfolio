"""Step 2: optimised raster planner (ideal targeting).

For each modality (intrinsic / nanodroplet) it searches
  overdrive (peak / threshold), lateral spot spacing s_l (hexagonal), axial layer spacing s_a,
  inset of the outer spots from the PTV surface, positioner block size (10/15/20 mm; electronic steering
  covers +-block/2 with the steering loss from steering_loss.csv), and the total pulse rate (PRF).
Pulses/spot follow from the kill model: every PTV voxel (except the worst 0.1 %) must get S <= 1 %.
Bubble-cloud memory: within a block, spots are fired in an interleaved order (each pulse goes to a spot
>= 3 mm from the last one, ASSUMPTION that neighbour memory is then negligible), so the same spot is
revisited every n_block/PRF seconds; e(dt) from Wang et al. 2012 discounts each pulse.
PRF cap = min(hardware 2000 Hz, skull dT <= 4 C from the A08 lumped model, element <= 1 MPa).
Constraint: destroyed (>= 90 % kill) tissue may stick out <= 1.5 mm beyond the PTV surface (ASSUMPTION).
Outputs: planner_search.csv, plan_by_size.csv, plan_T_sweep.csv, figures.
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools, csv, time
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import distance_transform_edt
import hk_common as H

h = 0.5
FM = np.load(H.OUT / "field_matrix.npz")
xs, zs, Hm = FM["xs"], FM["zs"], FM["H"]
G = float(FM["G"])
A_IDEAL = (np.abs(Hm @ np.ones(Hm.shape[1], np.complex64)) / G).reshape(len(xs), len(xs), len(zs))

steer = {}
for r in csv.DictReader(open(H.OUT / "steering_loss.csv")):
    steer.setdefault(r["direction"], []).append((float(r["offset_mm"]), float(r["rel_gain"])))
def gain_at(dx, dy, dz):
    """Approximate steering gain: product of lateral (radial) and axial factors."""
    lat = np.array(steer["lateral"]); axp = np.array(steer["axial"]); axm = np.array(steer["axial-"])
    gl = np.interp(np.hypot(dx, dy), lat[:, 0], lat[:, 1])
    ga = np.where(dz >= 0, np.interp(dz, axp[:, 0], axp[:, 1]), np.interp(-dz, axm[:, 0], axm[:, 1]))
    return gl * ga

def block_gain_stats(block):
    g = np.linspace(-block / 2, block / 2, 9)
    D = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1)
    gg = gain_at(*D)
    return float(np.sqrt(np.mean(1 / gg ** 2))), float(gg.min())   # heating factor (rms 1/g), worst gain


def lattice(R, s_l, s_a, inset):
    nz = int(np.ceil(R / s_a)) + 1; nl = int(np.ceil(2 * R / s_l)) + 2
    pts = []
    for k in range(-nz, nz + 1):
        z = k * s_a
        off = (s_l / 2, s_l / (2 * np.sqrt(3))) if k % 2 else (0.0, 0.0)
        i, j = np.meshgrid(np.arange(-nl, nl + 1), np.arange(-nl, nl + 1), indexing="ij")
        x = (i + j / 2) * s_l + off[0]; y = j * s_l * np.sqrt(3) / 2 + off[1]
        P = np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]
        pts.append(P)
    P = np.concatenate(pts)
    return P[np.linalg.norm(P, axis=1) <= R - inset]


def splat(P, n, origin, wts=None):
    """Trilinear splat of points (mm) onto an n^3 grid with voxel 0 at `origin` mm."""
    g = np.zeros((n, n, n))
    wts = np.ones(len(P)) if wts is None else wts
    f = (P - origin) / h; i0 = np.floor(f).astype(int); w = f - i0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ww = (w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * (w[:, 2] if dz else 1 - w[:, 2])
                ii = i0 + [dx, dy, dz]
                ok = np.all((ii >= 0) & (ii < n), axis=1)
                np.add.at(g, tuple(ii[ok].T), (ww * wts)[ok])
    return g


def grid_for(R):
    half = R + 8
    n = int(round(2 * half / h)) + 1
    ax = -half + h * np.arange(n)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    return n, ax, r


def dose_unit(P, kernel, n, ax):
    """Expected cavitation events per voxel for 1 pulse per spot, no memory loss."""
    return fftconvolve(splat(P, n, np.array([ax[0]] * 3)), kernel, mode="same")


def evaluate(mod, od, s_l, s_a, inset, R_ptv, R_gtv, grid=None, kernel_amp=None, edge_w=1.5):
    """Ideal-targeting dose. Spots within edge_w mm of the outer spot surface get f x more pulses
    (edge boost, f chosen to minimise total pulses). Returns pulses-per-n0 needed for S <= 1 % on
    99.9 % of PTV voxels, plus over-treatment outside the PTV."""
    n, ax, r = grid or grid_for(R_ptv)
    a = A_IDEAL if kernel_amp is None else kernel_amp
    kern = H.p_cav(od * H.MOD[mod]["p_t"] * a, mod)
    P = lattice(R_ptv, s_l, s_a, inset)
    edge = np.linalg.norm(P, axis=1) > (R_ptv - inset - edge_w)
    o = np.array([ax[0]] * 3)
    D_in = fftconvolve(splat(P[~edge], n, o), kern, mode="same")
    D_ed = fftconvolve(splat(P[edge], n, o), kern, mode="same")
    ptv = r <= R_ptv; out = r > R_ptv
    best = None
    for f in (1.0, 1.5, 2.0, 3.0, 4.0):
        D1 = D_in + f * D_ed
        q = np.quantile(D1[ptv], 0.001)
        if q <= 0:
            continue
        units = (np.sum(~edge) + f * np.sum(edge)) / q          # pulses (x n0 ln100) needed in total
        dest = D1 >= q / 2                 # S <= 10 % once the PTV gets S <= 1 % (n0-independent)
        over = float((r - R_ptv)[dest & out].max()) if (dest & out).any() else 0.0
        cand = dict(n_spots=len(P), n_edge=int(edge.sum()), edge_boost=f, q=float(q), overshoot_mm=round(over, 2),
                    collateral_mL=round(float((dest & out).sum() * h ** 3 / 1000), 3),
                    pulses_total_per_n0=float(np.log(1 / H.KILL_S) * units),
                    ppl_req_per_n0=float(np.log(1 / H.KILL_S) * units / len(P)))
        if cand["overshoot_mm"] <= 1.5 and (best is None or cand["pulses_total_per_n0"] < best["pulses_total_per_n0"]):
            best = cand
    if best is None:
        best = dict(n_spots=len(P), n_edge=int(edge.sum()), edge_boost=np.nan, q=0.0, overshoot_mm=99.0, collateral_mL=np.nan,
                    pulses_total_per_n0=np.inf, ppl_req_per_n0=np.inf)
    return best


CEM_LIMIT = 2.0     # min CEM43 in the skull (ASSUMPTION; brain thermal-damage onset ~ CEM43 2 min is often quoted)


def schedule(mod, od, n_spots, ppl_req, T, block, cycles=2, n0=None, dT_limit=H.DT_LIMIT, R_ptv=20.0):
    """Fastest schedule obeying skull dT <= dT_limit AND skull CEM43 <= 2 min (long treatments must run
    cooler). Returns dict or None if the element pressure limit is exceeded."""
    s = _schedule(mod, od, n_spots, ppl_req, T, block, cycles, dT_limit, R_ptv)
    if s is None or s["skull_CEM43_min"] <= CEM_LIMIT:
        return s
    lo, hi = 0.0, dT_limit
    for _ in range(30):
        mid = (lo + hi) / 2
        t = _schedule(mod, od, n_spots, ppl_req, T, block, cycles, mid, R_ptv)
        lo, hi = (mid, hi) if t["skull_CEM43_min"] <= CEM_LIMIT else (lo, mid)
    return _schedule(mod, od, n_spots, ppl_req, T, block, cycles, max(lo, 1e-3), R_ptv)


def _schedule(mod, od, n_spots, ppl_req, T, block, cycles, dT_limit, R_ptv):
    heat_f, gmin = block_gain_stats(block)
    thr = H.MOD[mod]["p_t"]
    p_el_c = od * thr / (T * G)                     # element pressure at the block centre
    p_el_max = p_el_c / gmin
    if p_el_max > H.P_EL_MAX:
        return None
    prf_heat = H.max_prf_heat(p_el_c * heat_f, cycles, dT_limit)
    cap = min(H.PRF_HW_MAX, prf_heat)
    vol_ptv = 4 / 3 * np.pi * R_ptv ** 3
    n_blocks = max(1, int(np.ceil(vol_ptv / block ** 3 * 1.3)))      # 1.3: partly filled edge blocks
    nb = n_spots / n_blocks
    best = None
    for prf in np.geomspace(20, cap, 200):
        e = H.mem_eff(nb / prf)
        ppl = ppl_req / e
        t = n_spots * ppl / prf + n_blocks * H.MOVE_S
        if best is None or t < best["t_s"]:
            best = dict(t_s=t, prf=prf, e=e, ppl=ppl)
    dT = H.heating_dT(p_el_c * heat_f, best["prf"], cycles)
    return dict(time_min=best["t_s"] / 60, PRF_Hz=round(best["prf"]), prf_cap_Hz=round(cap), mem_eff=round(best["e"], 3),
                pulses_per_spot=round(float(best["ppl"]), 1), ppl_effective=round(ppl_req, 1), block_mm=block,
                spots_per_block=round(nb), revisit_ms=round(nb / best["prf"] * 1000, 1),
                element_MPa_centre=round(p_el_c, 3), element_MPa_max=round(p_el_max, 3), skull_dT_C=round(dT, 2),
                skull_CEM43_min=round(H.cem43_skull(dT, best["t_s"] / 60), 3), cycles=cycles)


SIZES = (10, 20, 30, 40)       # tumour diameters, mm; PTV = +5 mm margin


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    # search on a 2 cm tumour (PTV radius 15 mm); results scale to other sizes
    R_ptv = 15.0; gr = grid_for(R_ptv)
    for mod in ("intrinsic", "nanodroplet"):
        for od, s_l, s_a, inset in itertools.product(H.MOD[mod]["od_grid"], (0.75, 1.0, 1.5, 2.0),
                                                      (1.5, 2.0, 3.0), (-1.0, -0.5, 0.0)):
            ev = evaluate(mod, od, s_l, s_a, inset, R_ptv, R_ptv - 5, grid=gr)
            ppl_req = ev["ppl_req_per_n0"] * H.MOD[mod]["n0"]
            if not np.isfinite(ppl_req) or ppl_req > 1e5:
                continue
            sch = [schedule(mod, od, ev["n_spots"], ppl_req, 0.40, b, R_ptv=R_ptv) for b in (10, 15, 20)]
            sch = [s for s in sch if s]
            if not sch:
                continue
            s = min(sch, key=lambda d: d["time_min"])
            rows.append(dict(modality=mod, overdrive=od, s_lat_mm=s_l, s_ax_mm=s_a, inset_mm=inset, **ev,
                             **{k: s[k] for k in ("time_min", "PRF_Hz", "pulses_per_spot", "block_mm", "mem_eff", "skull_dT_C",
                                                  "element_MPa_max")}))
        print(mod, "searched", f"{time.time()-t0:.0f}s", flush=True)
    for r in rows:
        r["time_min"] = round(r["time_min"], 2)
    H.A.write_csv(H.OUT / "planner_search.csv", rows)
    best = {}
    for mod in ("intrinsic", "nanodroplet"):
        ok = [r for r in rows if r["modality"] == mod and r["overshoot_mm"] <= 1.5]
        b = min(ok, key=lambda r: r["time_min"])
        best[mod] = b
        print("BEST", mod, b)
    np.save(H.OUT / "best_plans.npy", best, allow_pickle=True)
