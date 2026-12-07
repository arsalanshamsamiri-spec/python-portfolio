"""Grid of IQ simulations: per (f0, PRF) x TNR x BTR, paired baseline / +20% CBV ensembles."""
import os, sys; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, time, scipy.fft as sfft, fus_iq as F
TNR = np.arange(0, 70, 10)
BTR = np.arange(-70, -10, 10)
X_ACT = 0.20
def run(f0, prf, nimg=20, seed=0, motion=None, tag=None):
    rng = np.random.default_rng(seed)
    masks = F.family_masks(rng)
    ts = (sfft.fft2(F._cn(rng,(F.NZ,F.NX))), sfft.fft2(F._cn(rng,(F.NZ,F.NX))))
    out = np.zeros((len(TNR), len(BTR), nimg, 2, len(F.NC_LIST), 48), np.float32)
    bl = np.zeros((len(TNR), len(BTR), nimg, len(F.NC_LIST), 48), np.float32)  # blood-only PD through the mixture filter
    t0=time.time()
    for i in range(nimg):
        T, B, N = F.simulate_ensemble(rng, f0, 0.0, 0.0, prf=prf, motion=motion, masks=masks, tissue_spec=ts)
        for a, tnr in enumerate(TNR):
            for b, btr in enumerate(BTR):
                base = T + np.float32(10**(btr/20))*B + np.float32(10**(-tnr/20))*N
                act = base + np.float32(10**(btr/20)*(np.sqrt(1+X_ACT)-1))*B
                pd0,_,V,_ = F.svd_pd(base); pd1,_,_,_ = F.svd_pd(act)
                out[a,b,i,0] = F.roi_mean(pd0); out[a,b,i,1] = F.roi_mean(pd1)
        print(f0, prf, i, "%.0fs"%(time.time()-t0), flush=True)
    tag = tag or f"f{f0}_prf{int(prf)}"
    np.savez_compressed(f"grid/{tag}.npz", out=out, TNR=TNR, BTR=BTR, NC=F.NC_LIST, f0=f0, prf=prf, x=X_ACT)
if __name__=="__main__":
    os.makedirs("grid", exist_ok=True)
    jobs = [a.split(":") for a in sys.argv[1:]]
    for f0, prf in jobs:
        run(float(f0), float(prf), seed=int(float(f0)*100+float(prf)))
