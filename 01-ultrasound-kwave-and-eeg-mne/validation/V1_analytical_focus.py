"""V1: does our k-Wave set-up reproduce an exact analytical answer?
2D, water only, 300 and 500 kHz. A 48 mm arc of point sources focused 45 mm deep
(the SONIC-EEG array geometry), driven continuously. The exact 2D solution is the
sum of each source's free-space Green's function, G = -(i/4) H0^(1)(k r), with the
same phases. Compare the normalised field (shape, focus position, focal width)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import hankel1
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder2D import kspaceFirstOrder2DC
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from pathlib import Path
HERE = Path(__file__).resolve().parent
c0 = 1500.0
rows = []
fig, axs = plt.subplots(2, 3, figsize=(14, 8))
for j, (f0, dx) in enumerate([(300e3, 0.5e-3), (500e3, 0.5e-3), (500e3, 0.25e-3)]):
    Nx = int(round(80e-3 / dx)); Ny = int(round(70e-3 / dx))
    kg = kWaveGrid([Nx, Ny], [dx, dx]); dt = 0.2 * dx / c0; Nt = int(np.ceil(3 * 80e-3 / c0 / dt)); kg.setTime(Nt, dt)
    t = np.arange(Nt) * dt
    ia = int(round(5e-3 / dx)); n_el = 32; pitch = 1.5e-3
    ys = (np.arange(n_el) - (n_el - 1) / 2) * pitch
    jy = (Ny // 2 + np.round(ys / dx)).astype(int)
    focus = np.array([ia * dx + 45e-3, (Ny // 2) * dx])
    pos = np.stack([np.full(n_el, ia * dx), jy * dx], 1)
    d = np.linalg.norm(pos - focus, axis=1); ph = 2 * np.pi * f0 * (d - d.max()) / c0
    mask = np.zeros((Nx, Ny), bool); mask[ia, jy] = True
    ramp = np.clip(t / (3 / f0), 0, 1)
    src = kSource(); src.p_mask = mask
    order = np.argsort(np.ravel_multi_index((np.full(n_el, ia), jy), (Nx, Ny), order="F"))  # F order of mask points
    src.p = (ramp[None] * np.sin(2 * np.pi * f0 * t[None] + ph[:, None]))[order]
    sens = kSensor(mask=np.ones((Nx, Ny), bool), record=["p"]); n_rec = int(np.ceil(2 / f0 / dt)); sens.record_start_index = Nt - n_rec + 1
    med = kWaveMedium(sound_speed=c0, density=1000)
    out = kspaceFirstOrder2DC(kg, src, sens, med, SimulationOptions(pml_size=20, pml_inside=False, save_to_disk=True, data_cast="single"),
                              SimulationExecutionOptions(is_gpu_simulation=False, show_sim_log=False))
    p = np.asarray(out["p"]); p = p if p.shape[0] == Nx * Ny else p.T
    tt = t[Nt - n_rec:]; M = np.stack([np.cos(2*np.pi*f0*tt), np.sin(2*np.pi*f0*tt)], 1)
    ab = np.linalg.pinv(M) @ p.T; A_kw = np.abs(ab[0] - 1j*ab[1]).reshape((Nx, Ny), order="F")
    X, Y = np.meshgrid(np.arange(Nx) * dx, np.arange(Ny) * dx, indexing="ij")
    k = 2 * np.pi * f0 / c0; P = np.zeros((Nx, Ny), complex)
    for (px, py), phi in zip(pos, ph):
        r = np.hypot(X - px, Y - py); r[r < dx/2] = dx/2
        P += np.exp(-1j * phi) * hankel1(0, k * r)
    A_an = np.abs(P)
    roi = X > ia * dx + 10e-3                     # compare beyond 10 mm (away from the near-source singularities)
    a1 = A_kw / A_kw[roi].max(); a2 = A_an / A_an[roi].max()
    pk1 = np.unravel_index(np.argmax(np.where(roi, a1, 0)), a1.shape); pk2 = np.unravel_index(np.argmax(np.where(roi, a2, 0)), a2.shape)
    def fwhm(a, pk, ax):
        line = a[pk[0], :] if ax == 1 else a[:, pk[1]]
        return (line >= 0.5 * a[pk]).sum() * dx * 1e3
    err = np.abs(a1 - a2)[roi]
    row = dict(f_kHz=f0/1e3, dx_mm=dx*1e3, ppw=c0/f0/dx, focus_shift_mm=float(np.hypot(*(np.array(pk1)-np.array(pk2)))*dx*1e3),
               fwhm_lat_kwave_mm=fwhm(a1, pk1, 1), fwhm_lat_exact_mm=fwhm(a2, pk2, 1),
               fwhm_axial_kwave_mm=fwhm(a1, pk1, 0), fwhm_axial_exact_mm=fwhm(a2, pk2, 0),
               rms_err_pct=float(np.sqrt((err**2).mean())*100), max_err_pct=float(err.max()*100),
               corr=float(np.corrcoef(a1[roi], a2[roi])[0, 1]))
    rows.append(row); print(json.dumps(row), flush=True)
    ext = [0, Ny*dx*1e3, Nx*dx*1e3, 0]
    axs[0, j].imshow(a1, extent=ext, cmap="magma", aspect="auto"); axs[0, j].set_title(f"k-Wave {f0/1e3:.0f} kHz, {dx*1e3} mm grid")
    axs[1, j].plot(np.arange(Nx)*dx*1e3, a1[:, pk1[1]], label="k-Wave"); axs[1, j].plot(np.arange(Nx)*dx*1e3, a2[:, pk2[1]], "--", label="exact")
    axs[1, j].set_xlabel("depth (mm)"); axs[1, j].set_title(f"on-axis, corr {row['corr']:.4f}"); axs[1, j].legend()
fig.suptitle("V1: k-Wave vs exact 2D solution (water), graph created with Python/matplotlib")
fig.tight_layout(); fig.savefig(HERE / "results" / "V1_analytical_focus.png", dpi=120)
json.dump(rows, open(HERE / "results" / "V1_analytical_focus.json", "w"), indent=1)
