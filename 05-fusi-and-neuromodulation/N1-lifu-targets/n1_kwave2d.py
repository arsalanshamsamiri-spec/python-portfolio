"""N1 validation: 2D k-Wave (full wave, 500 kHz, 0.5 mm grid) through ernie slices.

Checks whether the cheap ray phase screen (what the helmet computes from a skull map) gets close to
full time reversal (oracle) and beats naive aiming, in a full-wave model with refraction,
reflections and reverberation. A 2D arc of 10 mm elements (radius 120 mm, +-75 deg) is the
helmet's cross-section. 2D = cylindrical skull, so absolute numbers differ from 3D; ratios are the point.

Runs per slice: water, naive, ray-corrected, TR (point source at target -> phases), each recorded p_max.
"""
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy import ndimage
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder2D import kspaceFirstOrder2DC
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions
import copy


def forder(mask):
    """Mask coordinates in MATLAB column-major order (k-Wave C++ source/sensor row order)."""
    idx = np.flatnonzero(mask.ravel(order="F"))
    return np.array(np.unravel_index(idx, mask.shape, order="F")).T
from n1_common import load_ernie, mni_to_subject, subj_to_vox, PROPS, BONE, OUT, TARGETS
from n1_ray import Volume, trace, ray_weights, OMEGA, K_W

F0 = 5e5; DX = 0.75e-3; dxm = DX * 1e3   # 4 points per wavelength in water (k-space PSTD is accurate at 3-4 PPW)
NG = 360                     # 270 mm square
PML = 20

lab3, aff = load_ernie()
origin = aff[:3, 3]


def slice_labels(T, plane):
    """2D label slice through target T. plane 'coronal' (x,z) or 'sagittal' (y,z). Grid centred on T."""
    off = (np.arange(NG) - NG // 2) * dxm
    if plane == "coronal":
        e1, e2 = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    else:
        e1, e2 = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    A, B = np.meshgrid(off, off, indexing="ij")
    P = T + A[..., None] * e1 + B[..., None] * e2
    vi = subj_to_vox(P.reshape(-1, 3), aff).T
    g = ndimage.map_coordinates(lab3, vi, order=0, mode="constant", cval=0).reshape(NG, NG)
    return g, e1, e2


def medium_from(g, water=False):
    if water:
        return kWaveMedium(sound_speed=1500, density=1000, alpha_coeff=0.0022, alpha_power=1.5)
    c = np.zeros(g.shape, np.float32); rho = np.zeros(g.shape, np.float32); al = np.zeros(g.shape, np.float32)
    pr = dict(PROPS); pr[11] = (1500, 1000, 0.0022)   # air cavities -> water in 2D k-Wave (stability); ray model blocks them
    for k, (ck, rk, ak) in pr.items():
        m = g == k
        c[m], rho[m], al[m] = ck, rk, ak
    return kWaveMedium(sound_speed=c, density=rho, alpha_coeff=al, alpha_power=1.5)


def arc_elements(g, tilt_deg=0.0, R=120.0):
    """Element centres on an arc around the grid centre, axis tilted by tilt_deg from +z (2nd grid axis)."""
    step = 10.5 / R
    th = np.arange(-np.deg2rad(75), np.deg2rad(75) + 1e-9, step)
    th = th - th.mean() + np.deg2rad(tilt_deg)
    c = NG // 2
    els = []
    for t in th:
        u = np.array([np.sin(t), np.cos(t)])     # (axis0, axis1) direction from target to element
        tang = np.array([u[1], -u[0]])
        pts = []
        for s in np.arange(-5 + dxm / 2, 5, dxm):
            p = c + (u * R + tang * s) / dxm
            pts.append(np.round(p).astype(int))
        pts = np.unique(np.array(pts), axis=0)
        ctr = c + u * R / dxm
        # element must be in water with 8 mm gap to tissue
        ok = all(0 <= q[0] < NG and 0 <= q[1] < NG for q in pts)
        if ok:
            rr = int(8 / dxm); near = g[max(int(ctr[0]) - rr, 0):int(ctr[0]) + rr + 1, max(int(ctr[1]) - rr, 0):int(ctr[1]) + rr + 1]
            ok = not (near > 0).any()
        if ok:
            els.append((ctr, pts, u))
    return els


def run(med, mask, sig, Nt, dt, record="p_max", sens_mask=None):
    kg = kWaveGrid([NG, NG], [DX, DX]); kg.setTime(Nt, dt)
    s = kSource(); s.p_mask = mask; s.p = sig
    sm = np.ones((NG, NG), bool) if sens_mask is None else sens_mask
    so = SimulationOptions(pml_size=PML, pml_inside=False, save_to_disk=True, data_cast="single")
    eo = SimulationExecutionOptions(is_gpu_simulation=False, show_sim_log=False, num_threads=1)
    o = kspaceFirstOrder2DC(kg, s, kSensor(mask=sm, record=[record]), med, so, eo)
    v = np.asarray(o[record])
    return v.ravel().reshape((NG, NG), order="F") if record == "p_max" else v


def main(ti, plane, tilt):
    name, mni = TARGETS[ti][0], TARGETS[ti][1]
    T = mni_to_subject(np.array(mni, float))[0]
    g, e1, e2 = slice_labels(T, plane)
    els = arc_elements(g, tilt)
    n = len(els)
    mask = np.zeros((NG, NG), bool)
    owner = {}
    for k, (_, pts, _) in enumerate(els):
        for q in pts:
            mask[q[0], q[1]] = True; owner[(q[0], q[1])] = k
    mpts = forder(mask)                            # F order = k-Wave C++ source row order
    own = np.array([owner[(a, b)] for a, b in mpts])
    dt = 0.3 * DX / 2800.0
    Nt = int(np.ceil(205e-6 / dt))
    t = np.arange(Nt) * dt
    ramp = np.clip(t / (3 / F0), 0, 1)
    ctr = np.array([e[0] for e in els]); c = NG // 2
    r_el = np.linalg.norm(ctr - c, axis=1) * dxm * 1e-3

    # ray model in 2D: trace through the 2D slice (Volume with 2D -> pad to 3D)
    vol = Volume(g[:, :, None].repeat(3, 2), dxm, (0, 0, -dxm))
    el3 = np.c_[ctr * dxm, np.zeros(n)]
    tr = trace(vol, el3, np.array([c * dxm, c * dxm, 0.0]), step=0.25)
    tau, A = ray_weights(tr)
    ph_naive = K_W * r_el
    ph_ray = K_W * r_el + OMEGA * tau

    # TR: point source at target, record at element centres
    tm = np.zeros((NG, NG), bool); tm[c, c] = True
    sens = np.zeros((NG, NG), bool)
    ci = np.round(ctr).astype(int)
    for q in ci: sens[q[0], q[1]] = True
    t0 = time.time()
    rec = run(medium_from(g), tm, (ramp * np.sin(2 * np.pi * F0 * t))[None], Nt, dt, "p", sens)
    sidx = forder(sens)
    if rec.shape[0] != len(sidx): rec = rec.T
    order = [np.where((sidx == q).all(1))[0][0] for q in ci]
    rec = rec[order]
    win = t > t[-1] - 20 / F0
    ph_tr = -np.angle((rec[:, win] * np.exp(-1j * 2 * np.pi * F0 * t[win])[None]).sum(1))
    # Convert TR phase to the same convention: drive sin(wt + phi)
    out = {}
    fields = {}
    for key, ph, water in [("water", ph_naive, True), ("naive", ph_naive, False), ("ray", ph_ray, False), ("tr", None, False)]:
        if key == "tr":
            phi = ph_tr
        else:
            phi = ph                      # drive sin(w t + phi_e): arrival sin(w t - k r_e - w tau_e + phi_e)
        sig = ramp[None] * np.sin(2 * np.pi * F0 * t[None] + phi[own][:, None])
        fields[key] = run(medium_from(g, water), mask, sig, Nt, dt)
        print(f"  {key}: {time.time()-t0:.0f}s", flush=True)
    brain = np.isin(g, [1, 2, 3, 9])
    W = fields["water"][c, c]
    for k, f in fields.items():
        fb = np.where(brain, f, 0) if k != "water" else f
        m = np.unravel_index(fb.argmax(), fb.shape)
        out[k] = dict(at_target_pct=float(100 * f[c, c] / W), peak_pct=float(100 * fb.max() / W),
                      shift_mm=float(np.hypot(m[0] - c, m[1] - c) * dxm))
    # 2D ray model prediction (1/sqrt(r) spreading, phase screen), % of water at target
    def ray2d(phd, AA, tt):
        return np.abs((AA / np.sqrt(r_el) * np.exp(1j * (phd - K_W * r_el - OMEGA * tt))).sum())
    w = ray2d(ph_naive, np.ones(n), 0 * tau)
    out["ray_model"] = dict(naive_pct=float(100 * ray2d(ph_naive, A, tau) / w), corrected_pct=float(100 * ray2d(ph_ray, A, tau) / w))
    # phase error of ray phases vs TR phases (on elements with signal)
    d = np.angle(np.exp(1j * ((ph_ray - ph_ray.mean()) - (ph_tr - ph_tr.mean()))))
    d = np.angle(np.exp(1j * (d - np.angle(np.exp(1j * d).mean()))))
    out["ray_vs_tr_phase_rms_deg"] = float(np.degrees(np.sqrt((d ** 2).mean())))
    out.update(target=name, plane=plane, tilt=tilt, n_el=n)
    np.savez_compressed(OUT / f"kw2d_{ti:02d}_{plane}.npz", g=g, **{k: v.astype(np.float32) for k, v in fields.items()})
    print(json.dumps(out, indent=1), flush=True)
    return out


if __name__ == "__main__":
    res = []
    jobs = [(0, "sagittal", 0.0), (22, "coronal", 0.0), (20, "coronal", -30.0)]
    if len(sys.argv) > 1:
        jobs = [jobs[int(i)] for i in sys.argv[1:]]
    for j in jobs:
        res.append(main(*j))
        json.dump(res, open(OUT / ("kw2d_results_" + "_".join(sys.argv[1:]) + ".json"), "w"), indent=1)
