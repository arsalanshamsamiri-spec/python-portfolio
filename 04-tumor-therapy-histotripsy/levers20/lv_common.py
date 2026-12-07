"""
levers20 common model: a transparent 'heat budget' model of transcranial histotripsy treatment time.

time t solves   E_total / (60 t) = R_E(t) * k_heat
  E_total = N_pulses * cycles * p_el^2 * dose_mult   [MPa^2 * cycles]   (skull heat is proportional to this)
  R_E(t)  = the largest skull-heat rate [MPa^2 cycles / s] that a plan of length t may use without
            breaking the thermal limit. It falls with t because the skull heats toward steady state.

All R_E(t) curves are CALIBRATED on other agents' outputs (nothing re-tuned here):
  * 'A08'      : histo_kill planner (A08 lumped skull model, no cooling credit, skull <= +4 C and CEM43 <= 2 min)
  * 'chill_seq': thermal3d (3D Pennes on ernie, 15 C water, h 500 W/m2K), skull <= 45 C absolute,
                 off-target brain and scalp CEM43 < 2 min, positioner octants treated one after another
  * 'chill_int': same, octants interleaved in 20 s blocks so each skull patch rests (time-multiplexed foci)
  * 'chill_int47': same with skull <= 47 C (optimistic)
Pulse counts per tumour size come from histo_kill plan_by_size.csv (n0 = 30, 99 % kill, 1.5x dose margin,
overdrive 1.6 = 41.6 MPa, 0.75 x 1.5 mm hex raster, T = 0.40).
"""
import numpy as np

# ---------------- histo_kill plans (T 0.40, n0 30, 1.5x margin, overdrive 1.6) -----------------------------
P_EL = 0.803                       # MPa at the element, histo_kill centre value
HK = {  # tumour mm: (ptv_mL, n_spots, pulses_per_spot, t_2cyc, PRF_2cyc, t_1cyc, PRF_1cyc)
    10: (4.2, 5737, 35.3, 16.70, 204, 8.40, 407),
    20: (14.1, 19331, 32.5, 57.86, 182, 26.02, 407),
    30: (33.5, 45985, 29.1, 153.38, 146, 63.13, 357),
    40: (65.4, 89729, 27.6, 362.19, 114, 139.58, 299),
}
SIZES = [10, 20, 30, 40]


def n_pulses(size):
    v, ns, pps = HK[size][:3]
    return ns * pps


# ---------------- R_E(t) calibration points ----------------------------------------------------------------
def _hk_points():
    pts = []
    for s, (v, ns, pps, t2, f2, t1, f1) in HK.items():
        pts.append((t2, f2 * 2 * P_EL ** 2))
        pts.append((t1, f1 * 1 * P_EL ** 2))
    # 1.0x-margin plans from plan_by_size.csv (same limits)
    pts += [(11.16, 204 * 2 * P_EL ** 2), (35.18, 200 * 2 * P_EL ** 2), (90.61, 165 * 2 * P_EL ** 2),
            (204.76, 135 * 2 * P_EL ** 2)]
    pts.sort()
    return np.array(pts)


P3 = 0.602 ** 2 * 2                # thermal3d: unsteered element 0.602 MPa, 2-cycle pulses
TH3D = {   # from /home/user/work/runs/thermal3d (hist_main.log / histotripsy_plans_s2.csv), 26778 spots
    "chill_int": [(2.18, 2160.4 * P3), (23.09, 1015.6 * P3)],
    "chill_int47": [(1.38, 3524.7 * P3), (22.02, 1067.5 * P3)],
    "chill_seq": [(2.18, 2160.4 * P3), (32.84, 681.8 * P3)],
    "chill_plus2C": [(33.22, 141.3 * P3), (196.49, 119.3 * P3)],   # +2 C rise limit (cross-check only)
}
LONG_SLOPE = 0.20   # ASSUMPTION: log-log slope of R_E beyond the last calibration point (A08 curve: 0.15)


def R_E(t, curve):
    t = np.asarray(t, float)
    # no extrapolation toward shorter plans than were simulated (short-plan transients are not trusted)
    t = np.maximum(t, 8.4 if curve == "A08" else TH3D[curve][0][0] if curve in TH3D else t)
    if curve == "A08":
        p = _hk_points()
        lt, lr = np.log(p[:, 0]), np.log(p[:, 1])
        # monotone fit: least-squares line in log-log (data are close to a line)
        a, b = np.polyfit(lt, lr, 1)
        return np.exp(b + a * np.log(t))
    pts = np.array(TH3D[curve])
    lt, lr = np.log(pts[:, 0]), np.log(pts[:, 1])
    slope = (lr[-1] - lr[0]) / (lt[-1] - lt[0]) if len(pts) > 1 else -LONG_SLOPE
    out = np.where(np.log(t) <= lt[-1], lr[0] + slope * (np.log(t) - lt[0]),
                   lr[-1] - LONG_SLOPE * (np.log(t) - lt[-1]))
    return np.exp(out)


def solve_time(E, curve, k_heat=1.0, t_lo=0.2, t_hi=5000.0):
    """minutes such that E / (60 t) = R_E(t) * k_heat (E in MPa^2 cycles)."""
    f = lambda t: E / (60 * t) - R_E(t, curve) * k_heat
    lo, hi = t_lo, t_hi
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


PRF_CAP = {"conservative": 2000.0, "central": 2000.0, "optimistic": 5000.0}   # ASSUMPTION (histo_kill / thermal3d)


def plan_time(size, cycles=2, curve="A08", dose=1.0, accuracy=1.0, k_heat=1.0, vol_frac=1.0,
              sessions=1, T=0.40, prf_cap=2000.0):
    """per-session minutes. dose, accuracy, vol_frac multiply the pulse count; T rescales p_el (1/T).
    The pulse count carries the accuracy factor only partly (2x/1.5x margin = 1.33); the rest of ACC is drive."""
    N = n_pulses(size) * dose * min(accuracy, 1.333) * vol_frac / sessions
    p_el = P_EL * 0.40 / T
    if p_el > 1.0:   # 1 MPa element cap -> drop overdrive to 1.4 (histo_kill planner: x1.11 slower at equal heat,
        N *= 1.45     # i.e. 1.45x more pulses at 0.766x heat per pulse)
        p_el *= 1.4 / 1.6
    E = N * (accuracy / min(accuracy, 1.333)) * cycles * p_el ** 2
    t_heat = solve_time(E, curve, k_heat)
    return max(t_heat, N / prf_cap / 60.0)


# ---------------- scenario definitions ----------------------------------------------------------------------
# dose_mult: required pulses relative to histo_kill (which needs ~210 overlapping clouds per voxel incl. 1.5x)
DOSE = {"conservative": 1.00, "central": 0.48, "optimistic": 0.14}
# accuracy overhead (pulse/energy multiplier) to reach ~95-97 % complete kill (histo_kill MC: 2x margin
# instead of 1.5x, plus bubble-feedback drive raise in weak-skull patients)
ACC = {"conservative": 1.75, "central": 1.39, "optimistic": 1.33}   # MC median time ratio: echo-0.5mm 269/153, CT 214/153
THERM = {"conservative": "A08", "central": "chill_int", "optimistic": "chill_int47"}
APERTURE = {"conservative": 1.0, "central": 1.0, "optimistic": 1.4}   # more radiating area -> less skull heat/pulse
