"""Figure: SVD clutter filtering example (before/after) at 1.5 MHz, 40 mm depth through 6 mm skull, no contrast and with contrast."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import fus_iq as F
from analyze import tnr_btr
CASES=[(1.0,30,6.2,True,"1 MHz, 30 mm below scalp,\n6.2 mm skull, WITH microbubbles"),(1.0,30,6.2,False,"1 MHz, 30 mm below scalp,\n6.2 mm skull, NO contrast")]
from analyze import NOM
PC=dict(NOM); PC["tnr0"]+=5.0
fig, ax = plt.subplots(2, 5, figsize=(21, 8.4))
for row,(f0,dep,sk,con,lab) in enumerate(CASES):
    lam = 1.54/f0
    ext=[0, F.NX*F.DXL*lam, F.NZ*F.DZL*lam, 0]
    tnr, btr = tnr_btr(f0, dep-sk, sk, con, PC)
    rng=np.random.default_rng(5)
    T,B,N = F.simulate_ensemble(rng, f0, tnr, btr)
    M=T+B+N
    nc = 5 if row==0 else 3
    pd, sv, V, filt = F.svd_pd(M, nc_list=np.array([nc]), return_filtered_nc=nc)
    truth = np.mean(np.abs(B)**2,0)
    raw = np.mean(np.abs(M)**2,0)
    db = lambda a: 10*np.log10(a/np.max(raw))
    im=ax[row,0].imshow(20*np.log10(np.abs(M[0])/np.abs(M[0]).max()), cmap="gray", vmin=-50, vmax=0, extent=ext, aspect="auto"); ax[row,0].set_title("B-mode frame (dB)")
    plt.colorbar(im, ax=ax[row,0])
    im=ax[row,1].imshow(db(raw), cmap="hot", vmin=-30, vmax=0, extent=ext, aspect="auto"); ax[row,1].set_title("Power Doppler, NO filter (dB)\n= tissue clutter only")
    plt.colorbar(im, ax=ax[row,1])
    pdf = pd[0]; im=ax[row,2].imshow(10*np.log10(pdf/pdf.max()), cmap="hot", vmin=-12, vmax=0, extent=ext, aspect="auto")
    ax[row,2].set_title(f"Power Doppler after SVD (nc={nc}) (dB)\nclutter removed: {10*np.log10(raw.mean()/pdf.mean()):.0f} dB")
    plt.colorbar(im, ax=ax[row,2])
    for a in ax[row,:3]: a.set_xlabel("lateral (mm)"); a.set_ylabel("axial (mm, within patch)")
    import scipy.ndimage as ndi
    cc = np.corrcoef(ndi.uniform_filter(pdf,4).ravel(), ndi.uniform_filter(truth,4).ravel())[0,1]
    im=ax[row,3].imshow(10*np.log10(truth/truth.max()), cmap="hot", vmin=-12, vmax=0, extent=ext, aspect="auto")
    ax[row,3].set_title(f"TRUE blood power (dB)\ncorrelation with filtered PD r = {cc:.2f}"); plt.colorbar(im, ax=ax[row,3])
    ax[row,3].set_xlabel("lateral (mm)")
    s2 = sv**2/np.sum(sv**2)
    ax[row,4].semilogy(np.arange(1,len(sv)+1), s2, 'k.-', ms=3)
    ax[row,4].axvline(nc+0.5, color='r', ls='--', label=f"cutoff nc={nc}")
    ax[row,4].set_xlabel("singular value index"); ax[row,4].set_ylabel("normalised energy")
    ax[row,4].set_title("Singular value spectrum"); ax[row,4].legend()
    ax[row,0].text(-0.35, 0.5, f"{lab}\nTNR {tnr:.0f} dB\nblood/tissue {btr:.0f} dB", transform=ax[row,0].transAxes, fontsize=11, va="center", ha="right")
fig.suptitle("SVD clutter filter on simulated ultrafast Doppler (200 frames at 500 Hz): same depth and skull, with vs without microbubbles", fontsize=14)
fig.tight_layout(); fig.savefig("out/fig1_svd_filter_example.png", dpi=200)
print("ok")
