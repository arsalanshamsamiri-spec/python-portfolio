"""Step 5: does shock formation change the PEAK NEGATIVE pressure at the focus? (histotripsy-relevant)

Model: 1D converging spherical-wave Burgers equation (Hamilton & Blackstock, Nonlinear Acoustics, ch. 4)
along a ray from the 120 mm shell to the focus, with
  water (beta 3.5, 0.0022 dB/cm/MHz^2) from 120 mm to the skull (outer table at SKULL_DIST + 7 mm),
  skull: flat transmission T at f0 plus extra frequency-dependent loss for harmonics
         (bone 8 dB/(cm MHz^1.5) over 7 mm; harmonics lose much more than the fundamental),
  brain (beta = 1 + B/2A = 4.3 for B/A 6.6; 0.6 dB/cm/MHz^1.2; c 1546) from the skull to r_f = R/G.
Spherical convergence is handled by the stretched coordinate s = R ln(R/r) with P = p r / R, down to
r = 3 mm (inside that the focal diffraction zone; treated as linear). The focal waveform is then the time
derivative of the incoming wave (the Gouy phase step of a 3D focus), scaled by the helmet gain G = 129.5.
Lossless 1D Burgers alone keeps both peaks unchanged until shocks reach them; it is the derivative
(diffraction) step that turns a steepened incoming wave into a big p+ spike and a weaker p- ramp,
which is the known mechanism behind p- saturation in focused fields (Bessonova et al. 2009 Acoust. Phys.;
Canney et al. 2010 JASA). This model is a deliberately PESSIMISTIC (upper-bound) estimate of p- loss:
real wide-aperture fields concentrate distortion in a short focal zone.
Numerics: Godunov (exact Riemann) finite-volume scheme in retarded time + frequency-domain absorption
(operator splitting).
LIMITS: no diffraction (the focal Gouy phase shift, which in a real focused field makes p+ > p- even in
linear acoustics and limits how far shocks can steepen near the focus), single ray, homogeneous layers.
It is an order-of-magnitude check, not a KZK/k-Wave result. A04 (k-Wave with BonA) is the full version.
Outputs: shock_check.csv, figures/shock_check.png
"""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hk_common as H

F0 = 500e3; R = 0.120; G = 129.5
R_D = 3e-3   # m: below ~ the focal half-length (5.5 mm FWHM) the wave is no longer spherical -> linear (ASSUMPTION)
N = 8192; win = 24e-6
tau = (np.arange(N) - N / 2) * (win / N); dtau = win / N
f = np.fft.rfftfreq(N, dtau)

def pulse(cycles=2):
    t = tau + cycles / F0 / 2
    env = np.where((t >= 0) & (t <= cycles / F0), np.sin(np.pi * t * F0 / cycles) ** 2, 0.0)
    return -np.sin(2 * np.pi * F0 * t) * env       # starts with compression, has a strong rarefaction lobe

def godunov_step(P, b, ds):
    """dP/ds + d(F)/dtau = 0 with F = -b P^2 / 2 (waves with larger P arrive earlier). Exact Riemann solver."""
    u = -b * P                  # characteristic speed in tau per unit s
    # flux for f(P) = -b P^2/2 is concave in P; transform q = -P so flux b q^2/2 ... use generic Godunov
    PL = P; PR = np.roll(P, -1)
    fL = -b * PL ** 2 / 2; fR = -b * PR ** 2 / 2
    # concave flux: Godunov flux = max over [min, max] if PL > PR else min over interval
    Fint = np.where(PL <= PR, np.minimum(fL, fR), np.maximum(fL, fR))
    # check interior extremum at P = 0 (flux max 0)
    has0 = (np.minimum(PL, PR) < 0) & (np.maximum(PL, PR) > 0)
    Fint = np.where(has0 & (PL > PR), 0.0, Fint)
    return P - ds / dtau * (Fint - np.roll(Fint, 1))

def absorb(P, alpha_np_per_m_fn, dx):
    S = np.fft.rfft(P)
    S *= np.exp(-alpha_np_per_m_fn(f) * dx)
    return np.fft.irfft(S, N)

def a_water(fr): return 0.0022 * (fr / 1e6) ** 2 * 100 / 8.686
def a_brain(fr): return 0.6 * (fr / 1e6) ** 1.2 * 100 / 8.686
def a_bone(fr):  return 8.0 * (fr / 1e6) ** 1.5 * 100 / 8.686

def propagate(p_el_MPa, T, nonlinear=True, skull_dist=H.SKULL_DIST, cycles=2):
    P = pulse(cycles) * p_el_MPa * 1e6
    r_skull_out = (skull_dist + 7) * 1e-3; r_skull_in = skull_dist * 1e-3; r_f = R_D
    segs = [("water", R, r_skull_out, 3.5 / (1000 * 1500.0 ** 3), a_water),
            ("brain", r_skull_in, r_f, 4.3 / (1040 * 1546.0 ** 3), a_brain)]
    for name, r0, r1, b, afn in segs:
        if name == "brain":
            # skull: flat T at f0 plus extra harmonic loss relative to f0
            S = np.fft.rfft(P); extra = np.exp(-(a_bone(f) - a_bone(F0)) * 7e-3); extra[f < F0] = 1.0
            P = np.fft.irfft(S * T * extra, N)
        s0, s1 = R * np.log(R / r0), R * np.log(R / r1)
        s = s0
        while s < s1:
            if nonlinear:
                ds = min(0.4 * dtau / (b * np.abs(P).max() + 1e-30), s1 - s)
            else:
                ds = min(2e-3, s1 - s)
            if nonlinear:
                P = godunov_step(P, b, ds)
            r_mid = R * np.exp(-(s + ds / 2) / R)
            P = absorb(P, afn, ds * r_mid / R)     # physical path length dx = ds * r / R
            s += ds
    # Gouy step: the focal waveform of a converging spherical wave is the time derivative of the incoming
    # waveform (scaled so a sinusoid gets the linear gain G). Diffraction region (r < R_D) treated as linear.
    dP = np.gradient(P, dtau)
    p_focus = G * dP / (2 * np.pi * F0)
    return p_focus / 1e6

rows = []
if __name__ == "__main__":
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for T in (0.2, 0.4, 0.6):
        for p_el in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0):
            lin = propagate(p_el, T, nonlinear=False); nl = propagate(p_el, T, nonlinear=True)
            rows.append(dict(T=T, element_MPa=p_el, linear_pneg_MPa=round(-lin.min(), 2), nonlinear_pneg_MPa=round(-nl.min(), 2),
                             pneg_ratio=round(nl.min() / lin.min(), 3), linear_ppos_MPa=round(lin.max(), 2),
                             nonlinear_ppos_MPa=round(nl.max(), 2), ppos_ratio=round(nl.max() / lin.max(), 3)))
            print(rows[-1], flush=True)
            if T == 0.4 and p_el in (0.25, 0.6, 1.0):
                pass
        if T == 0.4:
            for p_el, c in ((0.6, "#c0392b"), (0.25, "#2471a3")):
                lin = propagate(p_el, T, False); nl = propagate(p_el, T, True)
                axs[0].plot(tau * 1e6, lin, "--", c=c, lw=1.5, label=f"linear, element {p_el} MPa")
                axs[0].plot(tau * 1e6, nl, "-", c=c, lw=2.2, label=f"nonlinear, element {p_el} MPa")
    H.A.write_csv(H.OUT / "shock_check.csv", rows)
    axs[0].set_xlim(-6, 6); axs[0].set_xlabel("time (µs)", fontsize=14); axs[0].set_ylabel("focal pressure (MPa)", fontsize=14)
    axs[0].axhline(-26, c="k", ls=":", lw=1); axs[0].text(-5.8, -24.5, "intrinsic threshold -26 MPa", fontsize=11)
    axs[0].legend(fontsize=10); axs[0].set_title("Focal waveform, skull T = 0.40", fontsize=14)
    for T, c in ((0.2, "#7d3c98"), (0.4, "#c0392b"), (0.6, "#d68910")):
        rr = [r for r in rows if r["T"] == T]
        axs[1].plot([r["linear_pneg_MPa"] for r in rr], [r["pneg_ratio"] for r in rr], "o-", c=c, lw=2, label=f"p− ratio, T={T}")
        axs[1].plot([r["linear_pneg_MPa"] for r in rr], [r["ppos_ratio"] for r in rr], "s--", c=c, lw=1.5, label=f"p+ ratio, T={T}")
    axs[1].axvline(26 * 1.6, c="k", ls=":"); axs[1].text(26 * 1.6 + 0.5, 0.95, "intrinsic plan\n1.6 × 26 MPa", fontsize=11)
    axs[1].axvline(10.8 * 1.4, c="gray", ls=":"); axs[1].text(10.8 * 1.4 + 0.5, 1.5, "droplet plan\n1.4 × 10.8 MPa", fontsize=11)
    axs[1].set_xlabel("linear focal peak negative pressure (MPa)", fontsize=14); axs[1].set_ylabel("nonlinear / linear", fontsize=14)
    axs[1].legend(fontsize=10, loc="lower left"); axs[1].set_title("Shocks raise p+ and (in this worst case) cut p−", fontsize=14)
    for a in axs: a.tick_params(labelsize=12); a.grid(alpha=0.3)
    fig.suptitle("Worst-case shock estimate: p− may be ~15 % low for droplets but ~1/3 low for intrinsic histotripsy (needs k-Wave check)", fontsize=14)
    fig.tight_layout(); fig.savefig(H.FIG / "shock_check.png", dpi=200)
