"""Ray geometry: distance from the tumour centre to the outer skull along each element's ray (ernie, CAD v3.1 layout).
Gives the skull 'concentration' (R/d)^2 per element, used instead of A08's single 40 mm guess."""
import sys, numpy as np, csv
sys.path.insert(0, "/home/user/work/sonic-eeg-code/ablate")
import ablate_common as A
lab, aff = A.load_ernie("/home/user/work/sonic-eeg-code/m2m_ernie")
tc = A.tumor_center(lab)
pos, _ = A.helmet_layout(np.array([0, 0, 1.0]))
bone = np.isin(lab, [4, 7, 8])
rows = []
for p in pos:
    u = p / np.linalg.norm(p)                      # from focus toward the element
    d_in = d_out = np.nan; inside = False
    for s in np.arange(0, 120, 0.5):
        v = np.round(tc + u * s).astype(int)
        if np.any(v < 0) or np.any(v >= lab.shape): break
        b = bone[tuple(v)]
        if b and not inside: d_in = s; inside = True
        if inside and not b and lab[tuple(v)] in (5, 0, 10): d_out = s; break
    rows.append((d_in, d_out))
rows = np.array(rows)
d = rows[:, 0]
print("rays hitting skull:", np.isfinite(d).sum(), "of", len(d))
conc = (A.SHELL_R_MM / d) ** 2
print("inner-skull distance mm: min %.1f median %.1f max %.1f" % (np.nanmin(d), np.nanmedian(d), np.nanmax(d)))
print("concentration (R/d)^2: median %.2f  p90 %.2f  max %.2f   (A08 used %.2f)" % (np.nanmedian(conc), np.nanpercentile(conc, 90), np.nanmax(conc), (120 / 40) ** 2))
print("skull thickness along ray mm: median %.1f" % np.nanmedian(rows[:, 1] - rows[:, 0]))
np.savetxt("skull_ray_geometry.csv", np.c_[pos, rows, conc], delimiter=",", header="x_mm,y_mm,z_mm,d_inner_skull_mm,d_outer_skull_mm,conc", comments="", fmt="%.3f")
