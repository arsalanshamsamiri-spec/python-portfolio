"""
Day 15 (threed): does the 2D skull-model conclusion carry over to 3D?

3D box of ernie (0.6 mm voxels, 64.8 mm along the beam x 60 x 60 mm), cut exactly like
11_ernie_3d_focus.py (the central plane of the box = the 2D TEST slice at the same z / angle).
A 27 x 27 matrix array (1.8 mm pitch = 0.6 lambda in water, 48.6 x 48.6 mm aperture), 3 mm of water
from the closest scalp, target 45 mm from the array, 500 kHz.

Methods (phases computed in a MODEL, then fired into the TRUE 3D ernie box):
  naive        straight-line delays in water
  ct           TR through the CT skull model (true scalp + bone, everything below the first bone = uniform brain)
  oracle       TR through the full truth
  layered_true per-element layered model water|soft|bone|brain, one vertical column per element,
               from the TRUE column under each element (travel-time-equivalent bone thickness at 2800 m/s),
               interpolated between elements (the 2D Day 13 model, made 3D)
  layered_e05 / layered_e10   layered_true + smooth random bone-thickness error, RMS 0.5 / 1.0 mm
               (zero mean, Gaussian-smoothed over sigma = 4.5 mm = 2.5 elements)

Run:  ./run.sh threed/run3d.py time           (time one sim)
      ./run.sh threed/run3d.py 140 0 [140 25 ...]   (positions: z angle pairs)
Every sim result is cached in threed/cache/, so the script can be stopped and restarted.
"""
from pathlib import Path
import sys, time, copy, os, uuid, json, csv, importlib.util
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder3D import kspaceFirstOrder3DC
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions

_s = importlib.util.spec_from_file_location("skull_echo", HERE.parent / "skull_echo.py")
se = importlib.util.module_from_spec(_s); _s.loader.exec_module(se)
PROPS, BONE, BRAIN, ASSUMED = se.PROPS, se.BONE, se.BRAIN, se.ASSUMED

F0 = 500e3
DX = 0.6e-3                  # 5 points per wavelength in water at 500 kHz
NA, NL = 108, 100            # 64.8 mm along the beam x 60 x 60 mm; + 2 x 10 PML outside = 128 x 120 x 120
ARRAY_IDX = 8
N_EL, PITCH_MM = 27, 1.8     # 27 x 27 matrix array, 48.6 mm aperture, pitch 0.6 lambda (no grating lobe up to the 28 deg edge rays)
ERR_SIGMA_MM = 4.5           # correlation length of the thickness errors
GAP_MM = 3.0
TARGET_DEPTH_MM = 45.0
PML = 10
DT = 0.3 * DX / 2800.0
NT = int(np.ceil(float(os.environ.get("T3D_TFAC", "1.7")) * NA * DX / 1500.0 / DT))
T = np.arange(NT) * DT
RAMP = np.clip(T / (3 / F0), 0, 1)
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)
TMP = HERE / "tmp"; TMP.mkdir(exist_ok=True)

EIDX = (NL // 2 + (np.arange(N_EL) - (N_EL - 1) / 2) * PITCH_MM / (DX * 1e3)).round().astype(int)
ARR = np.zeros((NA, NL, NL), bool); ARR[ARRAY_IDX][np.ix_(EIDX, EIDX)] = True
# elements in MATLAB (F) order = the order k-Wave uses for source rows / sensor rows
EL = np.array(np.unravel_index(np.flatnonzero(ARR.ravel(order="F")), ARR.shape, order="F")).T
TARGET = (ARRAY_IDX + int(round(TARGET_DEPTH_MM / (DX * 1e3))), NL // 2, NL // 2)


def load_ernie():
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(str(ROOT / "m2m_ernie" / "final_tissues.nii.gz")))
    return np.asarray(img.dataobj).squeeze().astype(np.uint8)


def cut_box(lab, z, ang_deg):
    """identical to 11_ernie_3d_focus.cut_box. axis 0 = beam, 1 = lateral (2D slice columns), 2 = up."""
    xs = np.nonzero(lab.any((1, 2)))[0]
    ys = np.nonzero((lab[:, :, z] > 0).any(0))[0]
    centre = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, float(z)])
    a = np.deg2rad(ang_deg)
    u = np.array([-np.sin(a), np.cos(a), 0.0]); v = np.array([np.cos(a), np.sin(a), 0.0]); w = np.array([0, 0, 1.0])
    ax = (np.arange(NA) - ARRAY_IDX) * DX * 1e3
    lt = (np.arange(NL) - NL // 2) * DX * 1e3

    def sample(origin):
        A, L, W = np.meshgrid(ax, lt, lt, indexing="ij")
        P = origin[:, None, None, None] + u[:, None, None, None] * A + v[:, None, None, None] * L + w[:, None, None, None] * W
        return ndimage.map_coordinates(lab, P, order=0, mode="constant", cval=0).astype(np.uint8)

    origin = centre - u * 150.0
    g = sample(origin)
    half = int(round(N_EL * PITCH_MM / 2 / (DX * 1e3)))
    ap = g[:, NL // 2 - half:NL // 2 + half, NL // 2 - half:NL // 2 + half] > 0
    first = np.argmax(ap, axis=0)[ap.any(0)].min()
    origin = origin + u * ((first - ARRAY_IDX) * DX * 1e3 - GAP_MM)
    return sample(origin)


def get_box(z, ang):
    p = CACHE / f"box_z{z}_a{ang:+03d}.npy"
    if p.exists(): return np.load(p)
    g = cut_box(load_ernie(), z, ang); np.save(p, g); return g


# ------------------------------------------------------------------ media
def medium_labels(g):
    c = np.zeros(g.shape, np.float32); rho = np.zeros(g.shape, np.float32); al = np.zeros(g.shape, np.float32)
    for k, (ck, rk, ak) in PROPS.items():
        mm = g == k; c[mm], rho[mm], al[mm] = ck, rk, ak
    return c, rho, al


def ct_labels(g):
    g = g.copy(); isb = np.isin(g, BONE)
    below = np.cumsum(isb, axis=0) > 0
    g[below & ~isb] = 2
    return g


def true_columns(g):
    """per element (32 x 32 x 4): water gap, soft to first bone, first bone run, travel-time-equivalent bone (mm)"""
    out = np.zeros((N_EL, N_EL, 4))
    for i, ci in enumerate(EIDX):
        for j, cj in enumerate(EIDX):
            col = g[ARRAY_IDX:, ci, cj]
            first = np.argmax(col > 0); fb = np.argmax(np.isin(col, BONE))
            if not np.isin(col, BONE).any():          # column misses the skull: water then brain-like tissue
                out[i, j] = (first * DX * 1e3, 0.0, 0.0, 0.0); continue
            run_ = np.isin(col[fb:], BONE); end = np.argmax(~run_) if (~run_).any() else len(run_)
            cb = np.array([PROPS[k][0] for k in col[fb:fb + end]])
            equiv = ASSUMED["bone"][0] * (DX * 1e3 / cb).sum()
            out[i, j] = (first * DX * 1e3, (fb - first) * DX * 1e3, end * DX * 1e3, equiv)
    return out


def error_field(rms, seed):
    rng = np.random.default_rng(seed)
    e = ndimage.gaussian_filter(rng.standard_normal((N_EL, N_EL)), ERR_SIGMA_MM / PITCH_MM, mode="reflect")
    e -= e.mean(); return e * rms / np.sqrt((e ** 2).mean())


def layered_medium(d0, d1, d2):
    """32x32 per-element thicknesses (mm) -> full 3D medium; bilinear between elements, nearest outside."""
    q = (np.arange(NL) - EIDX[0]) / (EIDX[1] - EIDX[0])
    Q1, Q2 = np.meshgrid(q, q, indexing="ij")
    f = lambda d: ndimage.map_coordinates(d, [Q1, Q2], order=1, mode="nearest")
    b0 = f(d0); b1 = b0 + f(d1); b2 = b1 + f(d2)
    depth = ((np.arange(NA) - ARRAY_IDX) * DX * 1e3)[:, None, None]
    c = np.empty((NA, NL, NL), np.float32); rho = np.empty_like(c); al = np.empty_like(c)
    for m, name in [(depth < b0, "water"), ((depth >= b0) & (depth < b1), "soft"),
                    ((depth >= b1) & (depth < b2), "bone"), (depth >= b2, "brain")]:
        m = np.broadcast_to(m, c.shape)
        ck, rk, ak = ASSUMED[name]; c[m], rho[m], al[m] = ck, rk, ak
    return c, rho, al


# ------------------------------------------------------------------ k-Wave
def run(med, mask, p_rows, record):
    kgrid = kWaveGrid([NA, NL, NL], [DX, DX, DX]); kgrid.setTime(NT, DT)
    if med is None:
        medium = kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.0022, alpha_power=1.5)
    else:
        c, rho, al = med
        medium = kWaveMedium(sound_speed=c, density=rho, alpha_coeff=al, alpha_power=1.5)
    src = kSource(); src.p_mask = mask; src.p = p_rows
    sens = kSensor(mask=np.ones((NA, NL, NL), bool) if record == "p_max" else ARR.copy(), record=[record])
    tag = f"t3d_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    so = SimulationOptions(pml_size=PML, pml_inside=False, save_to_disk=True, data_cast="single", data_path=str(TMP),
                           input_filename=f"{tag}_in.h5", output_filename=f"{tag}_out.h5")
    nth = int(os.environ.get("OMP_NUM_THREADS", "2"))
    eo = SimulationExecutionOptions(is_gpu_simulation=False, show_sim_log=False, num_threads=nth)
    try:
        out = kspaceFirstOrder3DC(kgrid, src, sens, medium, so, eo)
    finally:
        for fn in (so.input_filename, so.output_filename):
            try: os.remove(fn)
            except OSError: pass
    v = np.asarray(out[record])
    if record == "p_max":
        return v.ravel().reshape((NA, NL, NL), order="F")
    return v if v.shape[0] == ARR.sum() else v.T


def tr_record(med):
    """virtual source at the target, recorded on the elements -> complex 500 kHz amplitude per element (F order)"""
    m = np.zeros((NA, NL, NL), bool); m[TARGET] = True
    rec = run(med, m, (RAMP * np.sin(2 * np.pi * F0 * T))[None, :], "p")
    win = T > T[-1] - 20 / F0
    return (rec[:, win] * np.exp(-1j * 2 * np.pi * F0 * T[win])[None, :]).sum(1)


def fire(med, phases):
    return run(med, ARR, RAMP[None, :] * np.sin(2 * np.pi * F0 * T[None, :] + phases[:, None]), "p_max")


def naive_phases():
    d = np.linalg.norm((EL - np.array(TARGET)) * DX, axis=1)
    return 2 * np.pi * F0 * (d - d.max()) / 1500.0


def cached_tr(name, med_fn):
    f = CACHE / f"{name}_A.npy"
    if not f.exists():
        t0 = time.time(); np.save(f, tr_record(med_fn()))
        print(f"  TR {name}: {time.time()-t0:.0f} s", flush=True)
    return np.load(f)


def water_A():
    return cached_tr("water", lambda: None)


Z = {k: v[0] * v[1] for k, v in PROPS.items()}
ZW = 1500.0 * 1000.0


def recip_pct(A_truth, target_label, phases):
    """Pressure at the target (% of water, naive phases) for ANY phase set, from the truth TR recording.
    Reciprocity: firing element i with phase phi gives a target phasor A_i e^{i phi} x (Z_target / Z_water)
    (k-Wave's additive pressure source injects mass ~ p / (rho c) at the source voxel). Checked against
    direct fire simulations (see REPORT)."""
    Aw = water_A()
    pw = np.abs((Aw * np.exp(1j * naive_phases())).sum())
    return 100 * np.abs((A_truth * np.exp(1j * phases)).sum()) * Z[int(target_label)] / ZW / pw


def fire_water():
    p = CACHE / "fire_water.npz"
    if p.exists(): return dict(np.load(p))
    t0 = time.time(); pw = fire(None, naive_phases())
    d = dict(target=pw[TARGET], ax=pw[:, :, NL // 2].astype(np.float16), lat=pw[:, NL // 2, :].astype(np.float16))
    np.savez(p, **d); print(f"water fire {time.time()-t0:.0f} s", flush=True); return d


def stats(p, pw_t, inside):
    pb = np.where(inside, p, 0); pk = np.unravel_index(np.argmax(pb), pb.shape)
    return dict(at_target_pct=100 * p[TARGET] / pw_t, peak_pct=100 * pb[pk] / pw_t,
                shift_mm=float(np.linalg.norm((np.array(pk) - np.array(TARGET)) * DX * 1e3)))


def phase_err_deg(ph, ref):
    d = np.angle(np.exp(1j * (ph - ref))); d -= np.angle(np.exp(1j * d).mean())
    return float(np.degrees(np.sqrt((d ** 2).mean())))


METHODS = ["naive", "oracle", "ct", "layered_true", "layered_e05", "layered_e10"]


def do_position(z, ang, methods=METHODS, seeds=(0,), fires=()):
    pos = f"z{z:03d}_a{ang:+03d}"
    g = get_box(z, ang)
    tc = true_columns(g)
    np.save(CACHE / f"{pos}_columns.npy", tc)
    print(f"{pos}: target label {g[TARGET]}, bone run {tc[...,2].mean():.2f} mm mean ({tc[...,2].min():.1f}-{tc[...,2].max():.1f}), "
          f"equiv {tc[...,3].mean():.2f}, water gap {tc[...,0].min():.1f}-{tc[...,0].max():.1f} mm", flush=True)
    models = {
        "oracle": lambda: medium_labels(g),
        "ct": lambda: medium_labels(ct_labels(g)),
        "layered_true": lambda: layered_medium(tc[..., 0], tc[..., 1], tc[..., 3]),
    }
    for sd in seeds:
        sfx = "" if sd == 0 else f"_s{sd}"
        models[f"layered_e05{sfx}"] = (lambda sd=sd: layered_medium(tc[..., 0], tc[..., 1], np.maximum(tc[..., 3] + error_field(0.5, sd), 0.5)))
        models[f"layered_e10{sfx}"] = (lambda sd=sd: layered_medium(tc[..., 0], tc[..., 1], np.maximum(tc[..., 3] + error_field(1.0, sd), 0.5)))
    water_A()
    A = {k: cached_tr(f"{pos}_{k}", models[k]) for k in ["oracle"] + [k for k in models if k != "oracle" and
                                                                   (k in methods or k.split("_s")[0] in methods)]}
    phases = {"naive": naive_phases(), **{k: -np.angle(v) for k, v in A.items()}}
    lab_t = g[TARGET]
    rows = []
    for k, ph in phases.items():
        r = dict(slice=pos, method=k, at_target_pct=round(recip_pct(A["oracle"], lab_t, ph), 2), peak_pct="", shift_mm="",
                 phase_err_vs_oracle_deg=round(phase_err_deg(ph, phases["oracle"]), 1), bone_mm_mean=round(tc[..., 2].mean(), 2),
                 eval="reciprocity")
        if k in fires:
            pw = fire_water(); f = CACHE / f"{pos}_fire_{k}.npz"
            if not f.exists():
                t0 = time.time(); p = fire(medium_labels(g), ph)
                st = stats(p, pw["target"], np.isin(g, BRAIN))
                np.savez(f, ax=p[:, :, NL // 2].astype(np.float16), lat=p[:, NL // 2, :].astype(np.float16),
                         **{a: np.array(b) for a, b in st.items()})
                print(f"  fire {pos} {k}: {time.time()-t0:.0f} s", flush=True)
            d = np.load(f)
            r.update(fire_at_target_pct=round(float(d["at_target_pct"]), 2), peak_pct=round(float(d["peak_pct"]), 2),
                     shift_mm=round(float(d["shift_mm"]), 2))
        print(" ", r, flush=True); rows.append(r)
    return rows


if __name__ == "__main__":
    # usage: run3d.py [--fires naive,oracle] [--seeds 0,1] z ang [z ang ...]
    a = sys.argv[1:]; fires = (); seeds = (0,); meths = METHODS
    while a and a[0].startswith("--"):
        if a[0] == "--fires": fires = tuple(a[1].split(","))
        if a[0] == "--seeds": seeds = tuple(int(x) for x in a[1].split(","))
        if a[0] == "--methods": meths = ["naive"] + a[1].split(",")
        a = a[2:]
    print(f"grid {NA}x{NL}x{NL} (+PML {PML}), NT {NT}, {ARR.sum()} elements", flush=True)
    pos = [(int(a[i]), int(a[i + 1])) for i in range(0, len(a), 2)]
    for z, ang in pos:
        rows = do_position(z, ang, methods=meths, seeds=seeds, fires=fires)
        with open(HERE / "rows_partial.jsonl", "a") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
