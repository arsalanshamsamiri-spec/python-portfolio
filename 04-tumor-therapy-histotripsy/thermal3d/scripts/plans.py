"""
thermal3d plans: full treatment plans on ernie with the 3D Pennes model (th3d.py).

  python plans.py hist  [stride]   histotripsy (intrinsic + nanodroplet), orderings, pulses/spot, T sweep
  python plans.py hifu  [stride]   thermal ablation (CW, volumetric electronic sweep), with/without pauses, T sweep
Results are cached in cache_<kind>_s<stride>.pkl and written to results/*.csv.
"""
import sys, os, pickle, time, json
import numpy as np
import th3d as H

A = H.A
KIND = sys.argv[1] if len(sys.argv) > 1 else "hist"
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SRCFILE = os.environ.get("SRCFILE", f"src_s{STRIDE}.npz")
TAG = os.environ.get("TAG", "")
BONE_ABS = float(os.environ.get("BONE_ABS", "1.0"))
T_WATER = float(os.environ.get("T_WATER", "15"))
H_W = float(os.environ.get("H_WATER", str(H.H_WATER)))
os.makedirs("results", exist_ok=True)

PULSE_S = A.PULSE_CYCLES / A.F0          # 4 us
OVERDRIVE = 1.2
NL_FOCAL = 5.0          # ASSUMPTION: shock/bubble-enhanced focal absorption vs linear (histotripsy only)
R_CAP = 5000.0          # ASSUMPTION: max total pulse rate of the drive electronics (2 % duty at 2 cycles)
MOVE_S = 1.0            # ASSUMPTION: positioner move time between sectors (no sound during moves)
TAIL_S = 300.0          # cooling time simulated after the last pulse (late off-target peaks)
MAX_MIN = 240.0         # plans longer than this are not simulated ("too slow")
ALPHA_BRAIN = A.day6().PROPS[2][2] * 0.5 ** 1.5 * 100 / 8.686
RHOC_BRAIN = 1546 * 1046.0

LIMITS = {   # name: function(o) -> bool
    "therapy_skull45": lambda o: o["skull_peak"] <= 45 and o["off_cem"] < 2 and o["scalp_cem"] < 2,
    "therapy_skull47": lambda o: o["skull_peak"] <= 47 and o["off_cem"] < 2 and o["scalp_cem"] < 2,
    "therapy_skull50": lambda o: o["skull_peak"] <= 50 and o["off_cem"] < 2 and o["scalp_cem"] < 2,
    "stim_plus2C": lambda o: o["nonptv_rise"] <= 2.0,
}

m = H.build_model(STRIDE)
S = H.Solver(m, T_water=T_WATER, h_water=H_W)
src = np.load(SRCFILE)
B, V_EFF, G = src["B"], float(src["V_eff"]), float(src["G"])
sg = src["steer"]                   # d, g_lat, g_ax(-z, deeper), g_ax(+z, toward helmet)
keys = [str(k) for k in src["keys"]]
QINC = {}
for k in keys:
    q = src["q_" + k].astype(np.float64)
    q[m.bone] *= BONE_ABS
    QINC[k] = S.vec(q)
print("sources:", keys, "V_eff %.2f mm3, G %.1f, bone_abs %.2f" % (V_EFF * 1e9, G, BONE_ABS))
q_out = sum(float(src["q_c"][(m.lab > 0) & ~m.tissue].sum()) for _ in [0])
print("fraction of deposited power beyond the 125 mm crop: %.4f" % (q_out / float(src["q_c"][m.lab > 0].sum())))


def gain(d):
    """d: (n,3) steering offsets in the helmet frame (mm) -> focal gain relative to unsteered."""
    lat = np.hypot(d[:, 0], d[:, 1])
    gl = np.interp(lat, sg[:, 0], sg[:, 1])
    ga = np.where(d[:, 2] < 0, np.interp(-d[:, 2], sg[:, 0], sg[:, 2]), np.interp(d[:, 2], sg[:, 0], sg[:, 3]))
    return gl * ga


# ------------- spot raster (same rule as A08: lesion where p >= threshold at 1.2x overdrive, 0.7 spacing) ----------
def lesion_size():
    pos, _ = A.helmet_layout(np.array([0, 0, 1.0]))
    h = 0.125
    ax_ = np.arange(-4, 4 + h, h); az_ = np.arange(-8, 8 + h, h)
    fl = np.abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.c_[ax_, 0 * ax_, 0 * ax_], sub=2))
    fa = np.abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.c_[0 * az_, 0 * az_, az_], sub=2))
    lw = np.ptp(ax_[fl / fl.max() >= 1 / OVERDRIVE]) + h
    ll = np.ptp(az_[fa / fa.max() >= 1 / OVERDRIVE]) + h
    return lw, ll


LW, LL = lesion_size()
SX, SZ = 0.7 * LW, 0.7 * LL
g1 = np.arange(-H.PTV_R, H.PTV_R + 1e-6, SX); g3 = np.arange(-H.PTV_R, H.PTV_R + 1e-6, SZ)
GX, GY, GZ = np.meshgrid(g1, g1, g3, indexing="ij")
SP = np.c_[GX.ravel(), GY.ravel(), GZ.ravel()]
SP = SP[np.linalg.norm(SP, axis=1) <= H.PTV_R]
NSP = len(SP)
print(f"lesion per shot {LW:.2f} x {LL:.2f} mm -> spacing {SX:.2f} x {SZ:.2f} mm -> {NSP} spots")
SPV = m.tc + SP @ B.T                                   # voxel-frame mm
SPI = np.minimum(np.round(SPV / STRIDE).astype(int), np.array(m.shape) - 1)
SPF = S.idmap[SPI[:, 0], SPI[:, 1], SPI[:, 2]]
assert (SPF >= 0).all()
VOX = (STRIDE * 1e-3) ** 3
OCT = ["ppp", "mmm", "pmm", "mpp", "mpm", "pmp", "mmp", "ppm"]      # alternate far-apart octants
sgn = np.where(SP >= 0, "p", "m")
SEC = np.array(["".join(r) for r in sgn])
SEC_IDX = {k: np.flatnonzero(SEC == k) for k in OCT}
G_SEC = {k: gain(SP[i] - 10.0 * np.where(SP[i] >= 0, 1, -1)) for k, i in SEC_IDX.items()}
G_ELEC = gain(SP)
print("mean 1/g^2: positioner octants %.3f, electronic only %.3f; worst g %.3f / %.3f" % (
    np.mean(np.concatenate([1 / G_SEC[k] ** 2 for k in OCT])), np.mean(1 / G_ELEC ** 2),
    min(G_SEC[k].min() for k in OCT), G_ELEC.min()))


def focal_vec(idx, power_W):
    """Spread `power_W` of focal heating over the voxels of spots idx (uniform per spot)."""
    v = np.zeros(S.nT)
    np.add.at(v, SPF[idx], power_W / len(idx) / VOX)
    return v


# ---------------------------------- histotripsy ----------------------------------------------
def hist_schedule(R, Np, mode, T, thr, pause=None, block=20.0):
    p0 = OVERDRIVE * thr / (T * G)                      # MPa at the element (unsteered)
    duty = R * PULSE_S
    I_f = (OVERDRIVE * thr * 1e6) ** 2 / (2 * RHOC_BRAIN)
    E_pulse = 2 * ALPHA_BRAIN * I_f * V_EFF * NL_FOCAL * PULSE_S   # J per pulse in the focal spot
    if mode == "elec":
        secs = [("c", np.arange(NSP), G_ELEC)]
    else:
        secs = [(k, SEC_IDX[k], G_SEC[k]) for k in OCT]
    pats = []
    for k, idx, g in secs:
        q = duty * p0 ** 2 * np.mean(1 / g ** 2) * QINC[k] + focal_vec(idx, R * E_pulse)
        pats.append([len(idx) * Np / R, q])
    sched = []
    if mode in ("seq", "elec"):
        for i, (d, q) in enumerate(pats):
            if i and mode == "seq":
                sched.append((MOVE_S, None))
            sched.append((d, q))
    elif mode == "inter":
        rem = [p[0] for p in pats]
        while sum(rem) > 1e-9:
            for i in range(len(pats)):
                if rem[i] > 1e-9:
                    d = min(block, rem[i]); rem[i] -= d
                    sched.append((d, pats[i][1])); sched.append((MOVE_S, None))
        sched.pop()
    if pause:
        on, off = pause
        out = []; acc = 0.0
        for d, q in sched:
            while d > 1e-9:
                take = min(d, on - acc)
                out.append((take, q)); acc += take; d -= take
                if acc >= on - 1e-9:
                    out.append((off, None)); acc = 0.0
        sched = out
    return sched


def sched_time(s):
    return sum(d for d, _ in s)


CACHE_F = os.environ.get("CACHE_F", f"cache_{KIND}_s{STRIDE}{TAG}.pkl")
CACHE = pickle.load(open(CACHE_F, "rb")) if os.path.exists(CACHE_F) else {}


def evaluate(key, sched_fn, full=False):
    if key in CACHE and not full:
        return CACHE[key]
    s = sched_fn()
    t0 = time.time()
    o = S.run(s + [(TAIL_S, None)], record_every=10.0, full=full)
    o["treat_s"] = sched_time(s)
    o["wall_s"] = time.time() - t0
    keep = {k: (float(v) if isinstance(v, (int, float, np.number, np.bool_)) else v) for k, v in o.items() if k not in ("Tmax", "cem")}
    CACHE[key] = keep
    pickle.dump(CACHE, open(CACHE_F, "wb"))
    print(f"   {key}: treat {o['treat_s']/60:.1f} min, skull {o['skull_peak']:.2f} C (+{o['skull_rise']:.2f}), "
          f"off-brain CEM {o['off_cem']:.3g}, nonPTV rise {o['nonptv_rise']:.2f}, ptvCEMmin {o['ptv_cem_min']:.3g}  [{o['wall_s']:.0f}s]", flush=True)
    return o if full else keep


def fastest_rate(Np, mode, T, thr, pause=None):
    """Largest total pulse rate R (<= R_CAP) meeting each limit; returns dict limit -> (R, minutes, metrics)."""
    n_p = NSP * Np
    R_lo = n_p / (MAX_MIN * 60)
    grid = np.geomspace(R_lo, R_CAP, 6)
    key = lambda R: (KIND, "hist", Np, mode, round(T, 3), thr, pause, round(float(R), 4))
    ev = {}
    def f(R):
        if R not in ev:
            ev[R] = evaluate(key(R), lambda: hist_schedule(R, Np, mode, T, thr, pause))
        return ev[R]
    res = {}
    for name, lim in LIMITS.items():
        ok = [R for R in grid if lim(f(R))]
        if not ok:
            res[name] = None; continue
        lo = max(ok)
        if lo >= R_CAP:
            res[name] = (R_CAP, f(R_CAP)); continue
        hi = grid[np.searchsorted(grid, lo) + 1]
        for _ in range(4):
            mid = float(np.sqrt(lo * hi))
            if lim(f(mid)):
                lo = mid
            else:
                hi = mid
        res[name] = (lo, f(lo))
    return res


def run_hist():
    rows = []
    def add(label, Np, mode, T, thr, pause=None):
        print(f"== {label}: Np {Np}, mode {mode}, T {T}, thr {thr}, pause {pause}", flush=True)
        res = fastest_rate(Np, mode, T, thr, pause)
        p0 = OVERDRIVE * thr / (T * G)
        for name, v in res.items():
            r = dict(plan=label, threshold_MPa=thr, focal_MPa=round(OVERDRIVE * thr, 2), pulses_per_spot=Np, ordering=mode,
                     pause=str(pause) if pause else "", T=T, element_MPa_unsteered=round(p0, 3), n_spots=NSP, limit=name,
                     water_C=T_WATER, bone_abs_frac=BONE_ABS, stride_mm=STRIDE)
            if v is None:
                r.update(feasible=False, note=f"unsafe even at {MAX_MIN:.0f}-min pace")
            else:
                R, o = v
                r.update(feasible=True, total_pulse_rate_Hz=round(R, 1), per_spot_rate_note="interleave >= %d spots at <=100 Hz/spot" % int(np.ceil(R / 100)),
                         duty_pct=round(R * PULSE_S * 100, 4), treatment_min=round(o["treat_s"] / 60, 2),
                         under_20min=o["treat_s"] / 60 < 20, skull_peak_C=round(o["skull_peak"], 2), skull_rise_C=round(o["skull_rise"], 2),
                         scalp_peak_C=round(o["scalp_peak"], 2), offbrain_peak_C=round(o["off_peak"], 2), offbrain_rise_C=round(o["off_rise"], 2),
                         offbrain_CEM43_min=round(o["off_cem"], 4), skull_CEM43_min=round(o["skull_cem"], 4), scalp_CEM43_min=round(o["scalp_cem"], 4),
                         nonPTV_rise_C=round(o["nonptv_rise"], 2), capped_by_hardware=R >= R_CAP)
            rows.append(r)
            print("   ->", name, r.get("treatment_min"), "min @", r.get("total_pulse_rate_Hz"), "Hz", flush=True)
        A.write_csv(f"results/histotripsy_plans_s{STRIDE}{TAG}{'_'+os.environ.get('WHICH','main') if os.environ.get('WHICH','main')!='main' else ''}.csv", rows)
    which = os.environ.get("WHICH", "main")
    if which == "main":
        for Np in (10, 50, 100):
            for mode in ("elec", "seq", "inter"):
                add("intrinsic", Np, mode, 0.40, A.P_INTRINSIC_MPA)
            add("intrinsic", Np, "inter", 0.40, A.P_INTRINSIC_MPA, pause=(60.0, 60.0))
        for Np in (10, 50, 100):
            add("nanodroplet", Np, "inter", 0.40, A.P_NANODROP_MPA)
    elif which == "Tsweep":
        for T in (0.2, 0.3, 0.5, 0.6):
            for Np in (10, 50, 100):
                add("intrinsic", Np, "inter", T, A.P_INTRINSIC_MPA)
            add("nanodroplet", 50, "inter", T, A.P_NANODROP_MPA)
    elif which == "kw":
        Tk = float(os.environ.get("TKW", "0.288"))
        for Np in (10, 50, 100):
            add("intrinsic", Np, "elec", Tk, A.P_INTRINSIC_MPA)
        for Np in (10, 50, 100):
            add("nanodroplet", Np, "elec", Tk, A.P_NANODROP_MPA)
        for Np in (10, 50):
            add("intrinsic", Np, "elec", 0.40, A.P_INTRINSIC_MPA)
    elif which == "sens":
        for Np in (10, 50):
            add("intrinsic", Np, "inter", 0.40, A.P_INTRINSIC_MPA)


# ---------------------------------- thermal HIFU -------------------------------------------
def hifu_q(p_el, T, dwell="uniform", positioner=False):
    """Time-averaged CW heat (W/m^3) with the focus swept electronically over every spot of the PTV.
    p_el = element surface pressure (MPa). Focal pressure at spot = T*G*g*p_el (linear, NL factor 1)."""
    if positioner:
        parts = [(SEC_IDX[k], G_SEC[k], k) for k in OCT]
    else:
        parts = [(np.arange(NSP), G_ELEC, "c")]
    out = []
    for idx, g, k in parts:
        r = np.linalg.norm(SP[idx], axis=1) / H.PTV_R
        w = np.ones(len(idx)) if dwell == "uniform" else 1 + 4 * r ** 6
        w = w / w.sum()
        Ifs = (T * G * g * p_el * 1e6) ** 2 / (2 * RHOC_BRAIN)            # W/m^2 at each spot
        P = 2 * ALPHA_BRAIN * Ifs * V_EFF * w                               # W at each spot (time share)
        v = np.zeros(S.nT); np.add.at(v, SPF[idx], P / VOX)
        out.append(p_el ** 2 * QINC[k] + v)
    return out


def hifu_eval(p_el, T, dwell, pause, positioner=False, max_min=60.0, full=False):
    key = (KIND, "hifu", round(p_el, 4), T, dwell, pause, positioner, max_min)
    if key in CACHE and not full:
        return CACHE[key]
    qs = hifu_q(p_el, T, dwell, positioner)
    stop_state = {}
    def stop(Tv, cem):
        return cem[S.i_ptv].min() >= 240.0
    # build schedule in 10 s chunks (positioner sectors cycle every 10 s), with pauses if requested
    sched = []; tt = 0.0; k = 0
    on_acc = 0.0
    while tt < max_min * 60:
        if pause and on_acc >= pause[0] - 1e-9:
            sched.append((pause[1], None)); tt += pause[1]; on_acc = 0.0; continue
        d = 10.0 if not pause else min(10.0, pause[0] - on_acc)
        sched.append((d, qs[k % len(qs)])); k += 1; tt += d; on_acc += d
    t0 = time.time()
    o = S.run(sched, stop=stop, record_every=5.0, full=True)
    t_stop = o["stopped_at"]
    # continue cooling after stop to catch post-heating peaks and dose
    o2 = None
    if t_stop is not None:
        # restart from the stop state is not supported by Solver.run; approximate by re-running with the
        # exact schedule truncated at t_stop + tail
        cut = []; acc = 0.0
        for d, q in sched:
            if acc + d >= t_stop:
                cut.append((t_stop - acc, q)); break
            cut.append((d, q)); acc += d
        o = S.run(cut + [(TAIL_S, None)], record_every=5.0, full=full)
    o["treat_s"] = t_stop if t_stop is not None else np.inf
    o["reached"] = t_stop is not None
    o["wall_s"] = time.time() - t0
    keep = {k_: (float(v) if isinstance(v, (int, float, np.number, np.bool_)) else v) for k_, v in o.items() if k_ not in ("Tmax", "cem")}
    CACHE[key] = keep; pickle.dump(CACHE, open(CACHE_F, "wb"))
    print(f"   hifu p_el {p_el:.3f} T {T} {dwell} pause {pause} pos {positioner}: reached {o['reached']} in "
          f"{o['treat_s']/60:.2f} min, skull {o['skull_peak']:.1f} C, off-brain CEM {o['off_cem']:.3g} peak {o['off_peak']:.1f} C, "
          f"PTV min CEM {o['ptv_cem_min']:.3g}  [{o['wall_s']:.0f}s]", flush=True)
    return o if full else keep


def run_hifu():
    rows = []
    which = os.environ.get("WHICH", "main")
    confs = []
    if which == "main":
        for dwell in ("uniform", "edge"):
            for pause in (None, (20.0, 40.0)):
                confs.append((0.40, dwell, pause, False))
        confs.append((0.40, "edge", None, True))
    elif which == "Tsweep":
        for T in [float(x) for x in os.environ.get("TLIST", "0.2,0.3,0.5,0.6").split(",")]:
            confs.append((T, "edge", None, False))
    for T, dwell, pause, posi in confs:
        print(f"== HIFU T {T} dwell {dwell} pause {pause} positioner {posi}", flush=True)
        # p_el grid (MPa at the element, CW)
        grid = [0.02, 0.035, 0.05, 0.08, 0.12, 0.18, 0.3]
        ev = {p: hifu_eval(p, T, dwell, pause, posi) for p in grid}
        for name, lim in LIMITS.items():
            ok = [p for p in grid if lim(ev[p]) and ev[p]["reached"]]
            safe_any = [p for p in grid if lim(ev[p])]
            best = None
            if ok:
                lo = max(ok)
                i = grid.index(lo)
                if i + 1 < len(grid):
                    hi = grid[i + 1]
                    for _ in range(4):
                        mid = float(np.sqrt(lo * hi))
                        o = hifu_eval(mid, T, dwell, pause, posi)
                        if lim(o) and o["reached"]:
                            lo = mid
                        else:
                            hi = mid
                best = (lo, hifu_eval(lo, T, dwell, pause, posi))
            r = dict(plan="thermal_HIFU", T=T, dwell=dwell, pause=str(pause) if pause else "", positioner=posi, limit=name,
                     water_C=T_WATER, bone_abs_frac=BONE_ABS, stride_mm=STRIDE)
            if best is None:
                # report the closest attempt: highest safe p_el and the PTV dose it reached
                ps = max(safe_any) if safe_any else None
                r.update(feasible=False, note=("no safe drive reaches 240 CEM43 in the whole PTV within 60 min" +
                         (f"; highest safe drive {ps} MPa gives PTV min CEM43 {ev[ps]['ptv_cem_min']:.3g}, "
                          f"{100*ev[ps]['ptv_frac240']:.0f}% of PTV >= 240" if ps else "; unsafe at every drive tried")))
            else:
                p, o = best
                r.update(feasible=True, element_MPa_CW=round(p, 4), acoustic_power_W=round(594 * (p * 1e6) ** 2 * np.pi * 0.005 ** 2 / (2 * 1.5e6), 1),
                         focal_MPa_unsteered=round(T * G * p, 2), treatment_min=round(o["treat_s"] / 60, 2), under_20min=o["treat_s"] / 60 < 20,
                         skull_peak_C=round(o["skull_peak"], 2), skull_rise_C=round(o["skull_rise"], 2), scalp_peak_C=round(o["scalp_peak"], 2),
                         offbrain_peak_C=round(o["off_peak"], 2), offbrain_CEM43_min=round(o["off_cem"], 4),
                         skull_CEM43_min=round(o["skull_cem"], 4), nonPTV_rise_C=round(o["nonptv_rise"], 2),
                         tumor_CEM43_min=round(o["tumor_cem_min"], 1), ptv_CEM43_min=round(o["ptv_cem_min"], 1))
            rows.append(r)
            print("   ->", name, r.get("treatment_min"), r.get("note", ""), flush=True)
        A.write_csv(f"results/hifu_plans_s{STRIDE}{TAG}{'_'+which if which!='main' else ''}.csv", rows)


if __name__ == "__main__":
    if KIND == "hist":
        run_hist()
    elif KIND == "hifu":
        run_hifu()
