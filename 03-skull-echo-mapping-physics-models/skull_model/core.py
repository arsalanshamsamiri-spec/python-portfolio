"""skull_model core: cheap evaluation by reciprocity + the skull-model variants.

Reciprocity trick: the TR recording through the TRUE slice (source at the target, record at the 64 elements)
gives the complex transfer H_k element->target. Firing phases phi into the true slice then gives
  at_target_pct = K * |sum_k H_k exp(i phi_k)|,
with K calibrated per slice by ONE real evaluate() of the oracle phases (checked against real fires in
check_reciprocity). So every skull-model variant costs ONE sim (its own TR) instead of two.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import *
from scipy import ndimage

SM = HERE / "skull_model"; CACHE_SM = SM / "cache"; CACHE_SM.mkdir(exist_ok=True)
A = m.ASSUMED
CBR_ = A["brain"][0]
# d_peq = d_equiv - DIP_K * d_diploe for a compact|diploe(2300)|compact bone (exact for straight vertical rays)
DIP_K = (2800 / 2300 - 1) * (1 / CBR_) / (1 / CBR_ - 1 / 2800)


# ------------------------------------------------------------------ sims
def tr_complex(c, rho, a):
    """complex 500 kHz phasor at the 64 elements for a source at the target (phases = -angle)."""
    msk = np.zeros((NX, NY), bool); msk[m.TARGET] = True
    rec = m.run(c, rho, a, msk, (m.RAMP * np.sin(2 * np.pi * m.F0 * m.T_F))[None, :], m.ARRAY_MASK, m.NT_F, m.DT)
    if rec.shape[0] != m.N_ELEMENTS: rec = rec.T
    win = m.T_F > m.T_F[-1] - 20 / m.F0
    return (rec[:, win] * np.exp(-1j * 2 * np.pi * m.F0 * m.T_F[win])[None, :]).sum(1)


def cached_tr(key, build):
    p = CACHE_SM / f"tr_{key}.npy"
    if p.exists(): return np.load(p)
    c, rho, a = build()
    h = tr_complex(c, rho, a); np.save(p, h); return h


# ------------------------------------------------------------------ cases (slices)
def case_grid(name):
    """name: 'z148_a+160' style ernie slice, or 'p1150' thick procedural skull (extended to 256 rows)."""
    if name.startswith("p"):
        import gen_data
        s = int(name[1:]); g = gen_data.thick_skull(s) if s >= 1000 else gen_data.D14.random_skull(s)
        return extend(np.asarray(g, np.uint8))
    z = int(name[1:4]); a = int(name.split("_a")[1]); return get_slice(z, a)


K_BY_LABEL = {1: 0.10831, 2: 0.10831}   # WM and GM have identical properties; measured on z160_a+160 (0.10831) and z136_a+070 (0.10784)


def truth_info(name):
    """oracle transfer H (complex 64) + calibration K from one real evaluate of the oracle phases."""
    p = CACHE_SM / f"truth_{name}.npz"
    if p.exists(): return dict(np.load(p))
    g = case_grid(name)
    H = cached_tr(f"{name}__oracle", lambda: medium(g))
    lab = int(g[m.TARGET])
    kf = CACHE_SM / f"K_label{lab}.npy"
    if lab not in K_BY_LABEL and kf.exists(): K_BY_LABEL[lab] = float(np.load(kf))
    if lab in K_BY_LABEL:          # K only depends on the medium at the target pixel (TR source scaling): skip the evaluate
        K = K_BY_LABEL[lab]; pct = K * np.abs(H).sum()
        d = dict(H=H, K=K, oracle_pct=pct, oracle_peak=np.nan, oracle_shift=np.nan)
        np.savez(p, **d); return d
    st = evaluate(g, -np.angle(H))
    K = st["at_target_pct"] / np.abs(H).sum()
    if lab not in K_BY_LABEL: np.save(kf, K)
    d = dict(H=H, K=K, oracle_pct=st["at_target_pct"], oracle_peak=st["peak_pct"], oracle_shift=st["shift_mm"])
    np.savez(p, **d); return d


def predict_pct(name, phases):
    t = truth_info(name)
    return float(t["K"] * np.abs((t["H"] * np.exp(1j * np.asarray(phases))).sum()))


# ------------------------------------------------------------------ geometry helpers
def first_bone_geometry(g):
    """per column (all 256): first non-water row, first bone row, end of first contiguous bone run (rows, absolute)."""
    r0 = np.zeros(NY, int); rb = np.zeros(NY, int); re = np.zeros(NY, int)
    for c in range(NY):
        col = g[AR:, c]
        nz = np.nonzero(col > 0)[0]; r0[c] = AR + (nz[0] if len(nz) else len(col))
        b = np.nonzero(np.isin(col, BONE))[0]
        if len(b) == 0: rb[c] = re[c] = AR + len(col); continue
        fb = b[0]; run = np.isin(col[fb:], BONE); end = np.argmax(~run) if (~run).any() else len(run)
        rb[c] = AR + fb; re[c] = AR + fb + end
    return r0, rb, re


def set_props(c, rho, a, mask, props):
    c[mask], rho[mask], a[mask] = props


# ------------------------------------------------------------------ the variants
def v_ct(g):                       # scalp + bone exact, everything inside = label 2 (1546)
    return medium(ct_labels(g))


def v_ct_brain1530(g):             # CT but inside = assumed brain 1530
    c, rho, a = medium(ct_labels(g))
    _, rb, _ = first_bone_geometry(g)
    below = (np.arange(NX)[:, None] >= rb[None, :]) & ~np.isin(g, BONE)
    set_props(c, rho, a, below, A["brain"]); return c, rho, a


def v_ct_nodip(g):                 # CT but diploe (8) -> compact (7): true surfaces, bone all 2800
    gg = ct_labels(g); gg[gg == 8] = 7; return medium(gg)


def v_ct_assumed(g):               # CT surfaces, assumed props everywhere: soft 1610, bone 2800 (no diploe), brain 1530
    gg = ct_labels(g)
    c, rho, a = medium(gg)
    _, rb, _ = first_bone_geometry(g)
    rows = np.arange(NX)[:, None]
    soft = (gg > 0) & (rows < rb[None, :]) & ~np.isin(gg, BONE)
    set_props(c, rho, a, soft, A["soft"]); set_props(c, rho, a, np.isin(gg, BONE), A["bone"])
    set_props(c, rho, a, (rows >= rb[None, :]) & ~np.isin(gg, BONE), A["brain"])
    return c, rho, a


def column_medium(top, bone_top, bone_bot, dip=None, props=None):
    """per-column layered model from boundaries in mm below the array face (floats, length NY, sub-pixel by area weighting
    is not done: boundaries are rounded the way layered_medium does, via depth < boundary).
    dip: optional (dip_top, dip_bot) rows of a diploe layer inside the bone."""
    P = dict(A, **(props or {}))
    rows = (np.arange(NX) - ARRAY_ROW_)[:, None] * DX * 1e3      # depth below the array face, mm (as layered_medium)
    c = np.zeros((NX, NY)); rho = np.zeros((NX, NY)); a = np.zeros((NX, NY))
    zones = [(rows < top, P["water"]), ((rows >= top) & (rows < bone_top), P["soft"]),
             ((rows >= bone_top) & (rows < bone_bot), P["bone"]), (rows >= bone_bot, P["brain"])]
    for mk, pr in zones: set_props(c, rho, a, mk & np.ones((NX, NY), bool), pr)
    if dip is not None:
        dt, db = dip; set_props(c, rho, a, (rows >= dt) & (rows < db) & (rows >= bone_top) & (rows < bone_bot),
                                P.get("diploe", (2300, 1700, 8.0)))
    return c, rho, a


ARRAY_ROW_ = AR


def mm_rows(d):
    """boundaries are kept in mm below the array face (column_medium compares depth in mm)"""
    return np.asarray(d, float)


def elem_params(g):
    """per-element TRUE parameters (mm below the array face), the oracle version of what the echoes must give:
    d_water, d_soft, d_bone (first run), d_equiv (travel-time equivalent at 2800), d_outer_table, d_diploe."""
    t = m.true_layers(g)
    out_t = np.zeros(64); dip = np.zeros(64)
    for i, cc in enumerate(m.ELEM_COLS):
        col = g[AR:, cc]; fb = int(round((t[i, 0] + t[i, 1]) / 0.3)); n = int(round(t[i, 2] / 0.3))
        run = col[fb:fb + n]; d8 = np.nonzero(run == 8)[0]
        if len(d8):
            out_t[i] = d8[0] * 0.3; dip[i] = len(d8) * 0.3          # total diploe material (islands excluded)
        else:
            out_t[i] = t[i, 2]; dip[i] = 0
    span = np.zeros(64); span_eq = np.zeros(64); peq = np.zeros(64)
    for i, cc in enumerate(m.ELEM_COLS):      # outer surface -> deepest bone within 30 mm (what the last strong echo sees)
        col = g[AR:, cc]; fb = int(round((t[i, 0] + t[i, 1]) / 0.3))
        b = np.nonzero(np.isin(col[fb:fb + 100], BONE))[0]; n = b[-1] + 1
        span[i] = n * 0.3
        cs = np.array([m.PROPS[k][0] for k in col[fb:fb + n]])
        span_eq[i] = A["bone"][0] * (0.3 / cs).sum()
        # PHASE-equivalent: the compact (2800) thickness that gives the same time to a FIXED depth, i.e. with brain (1530)
        # filling what the thinner/thicker model bone leaves: d (1/cb - 1/cbr) = sum dx (1/c - 1/cbr)
        peq[i] = (0.3 * (1 / cs - 1 / CBR_)).sum() / (1 / A["bone"][0] - 1 / CBR_)
    return dict(d_water=t[:, 0], d_soft=t[:, 1], d_bone=t[:, 2], d_equiv=t[:, 3], d_outer=out_t, d_diploe=dip,
                d_span=span, d_span_equiv=span_eq, d_peq=peq)


def interp_cols(v64, mode="flat"):
    """64 element values -> 256 columns. flat: hold the edge value (Day 13). linear: extrapolate the edge slope."""
    x = m.ELEM_COLS.astype(float); cols = np.arange(NY)
    y = np.interp(cols, x, v64)
    if mode == "linear":
        k = 6
        pl = np.polyfit(x[:k], v64[:k], 1); pr = np.polyfit(x[-k:], v64[-k:], 1)
        y = np.where(cols < x[0], np.polyval(pl, cols), y); y = np.where(cols > x[-1], np.polyval(pr, cols), y)
    return y


def v_layered(g, key="d_equiv", extrap="flat", props=None, smooth_mm=0.0, diploe=False, quant_mm=0.0):
    """column model from per-element true params. key: which bone thickness to use."""
    p = dict(elem_params(g))
    p["d_eqdip"] = p["d_equiv"] - DIP_K * p["d_diploe"]          # measurable form: time + diploe thickness
    if quant_mm > 0: p = {k: np.round(v / quant_mm) * quant_mm for k, v in p.items()}
    def sm(v):
        return ndimage.gaussian_filter1d(v, smooth_mm / 0.75, mode="nearest") if smooth_mm > 0 else v
    d0 = interp_cols(sm(p["d_water"]), extrap); d1 = interp_cols(sm(p["d_soft"]), extrap); d2 = interp_cols(sm(p[key]), extrap)
    top = mm_rows(d0); bt = mm_rows(d0 + d1); bb = mm_rows(d0 + d1 + d2)
    dp = None
    if diploe:
        do = interp_cols(sm(p["d_outer"]), extrap); dd = interp_cols(sm(p["d_diploe"]), extrap)
        dp = (mm_rows(d0 + d1 + do), mm_rows(d0 + d1 + do + dd))
    return column_medium(top, bt, bb, dp, props)


def v_column_true(g, bone="assumed"):
    """per-column (all 256 columns) TRUE first-bone-run geometry, assumed props: removes element interpolation/extrapolation."""
    r0, rb, re = first_bone_geometry(g)
    f = lambda r: (r - AR) * DX * 1e3
    return column_medium(f(r0), f(rb), f(re))


def v_ct_flatout(g):
    """CT inside the array span, flat (edge column repeated) outside: the lateral-extrapolation test from the CT side"""
    gg = ct_labels(g).copy(); l, r = m.ELEM_COLS[0], m.ELEM_COLS[-1]
    gg[:, :l] = gg[:, [l]]; gg[:, r + 1:] = gg[:, [r]]
    return medium(gg)


VARIANTS = {
    "ct": v_ct,
    "ct_brain1530": v_ct_brain1530,
    "ct_nodip": v_ct_nodip,
    "ct_assumed": v_ct_assumed,
    "column_true": v_column_true,
    "layered_run_flat": lambda g: v_layered(g, "d_bone"),
    "layered_eq_flat": lambda g: v_layered(g, "d_equiv"),          # = Day 13 layered model, perfect thickness
    "layered_eq_lin": lambda g: v_layered(g, "d_equiv", "linear"),
    "layered_dip_flat": lambda g: v_layered(g, "d_bone", diploe=True),
    "layered_dip_lin": lambda g: v_layered(g, "d_bone", "linear", diploe=True),
    "ct_flatout": v_ct_flatout,
    "layered_span_flat": lambda g: v_layered(g, "d_span"),
    "layered_peq_flat": lambda g: v_layered(g, "d_peq"),
    "layered_peq_lin": lambda g: v_layered(g, "d_peq", "linear"),
    "layered_eqdip_flat": lambda g: v_layered(g, "d_eqdip"),
    "layered_peq_s1": lambda g: v_layered(g, "d_peq", smooth_mm=1.0),
    "layered_peq_s3": lambda g: v_layered(g, "d_peq", smooth_mm=3.0),
    "layered_peq_q1": lambda g: v_layered(g, "d_peq", quant_mm=1.0),
    "layered_eq_q1": lambda g: v_layered(g, "d_equiv", quant_mm=1.0),
    "layered_spaneq_flat": lambda g: v_layered(g, "d_span_equiv"),
    "layered_spaneq_lin": lambda g: v_layered(g, "d_span_equiv", "linear"),
}


NOISE_KEYS = {"eq": ["d_water", "d_soft", "d_equiv"], "peq": ["d_water", "d_soft", "d_peq"],
              "eqdip": ["d_water", "d_soft", "d_equiv", "d_diploe"],
              "eqspan": ["d_water", "d_soft", "d_span_equiv", "d_span"]}
BONEKEY = {"eq": "d_equiv", "peq": "d_peq", "eqdip": "d_eqdip", "eqspan": "d_eqspan"}


def smooth_noise(rng, sigma_mm, corr_el, n=64):
    x = rng.standard_normal(n + 8 * max(corr_el, 1))
    if corr_el > 0: x = ndimage.gaussian_filter1d(x, corr_el)
    x = x[4 * max(corr_el, 1):4 * max(corr_el, 1) + n]
    return sigma_mm * x / x.std()


def noisy_params(g, model, sigma, seed, corr=3, keys=None):
    """true per-element params + smooth zero-mean noise of RMS sigma (mm) on each measured parameter"""
    p = dict(elem_params(g)); rng = np.random.default_rng(seed)
    for k in (keys or NOISE_KEYS[model]):
        p[k] = p[k] + smooth_noise(rng, sigma, corr)
    p["d_water"] = np.clip(p["d_water"], 0, None); p["d_soft"] = np.clip(p["d_soft"], 0, None)
    p["d_diploe"] = np.clip(p["d_diploe"], 0, None)
    p["d_eqdip"] = p["d_equiv"] - DIP_K * p["d_diploe"]
    p["d_eqspan"] = (p["d_span_equiv"] / 2800 - p["d_span"] / CBR_) / (1 / 2800 - 1 / CBR_)
    return p


def medium_from_params(p, bonekey, extrap="flat"):
    d0 = interp_cols(p["d_water"], extrap); d1 = interp_cols(p["d_soft"], extrap); d2 = interp_cols(np.clip(p[bonekey], 0, None), extrap)
    return column_medium(d0, d0 + d1, d0 + d1 + d2)


def build_variant(g, var):
    if var.startswith("nz-"):          # nz-<model>-<sigma>-<seed>
        _, model, sig, seed = var.split("-")
        return medium_from_params(noisy_params(g, model, float(sig), int(seed)), BONEKEY[model])
    return VARIANTS[var](g)


def run_variant(name, var):
    g = case_grid(name)
    h = cached_tr(f"{name}__{var}", lambda: build_variant(g, var))
    return h
