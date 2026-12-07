import sys; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
cbs=[2300,2550,2800,3100]
out=CH/'cacheV'; out.mkdir(exist_ok=True)
ids=sys.argv[1:] or [f.stem for f in sorted((CH/'cacheA').glob('*.npz'))]
for i in ids:
    A=dict(np.load(CH/'cacheA'/f'{i}.npz')); t=A['truth']; o=A['oracle']
    d=load(i); r=deconv(d['echo_bb0'],Q['eps'])
    line=[]; V={}
    for cb in cbs:
        I2=image2(r,A['zo'],cb=cb/1000); B=dict(A,I2=I2)
        est,zb=stage_b(B)
        ce=np.searchsorted(COLS, m.ELEM_COLS)
        # focus score: mean over columns of the picked negative amplitude (normalised by outer amplitude)
        jj=np.clip(np.round((zb-ZB[0])/DZ).astype(int),0,len(ZB)-1)
        foc=np.mean(-I2[jj,np.arange(len(XI))]/A['amp'])
        en=np.mean(I2[ZB>=1.5]**2)/np.mean(A['amp']**2)
        c=coh(phases_est(est,cb,scale=False),o)
        V[cb]=dict(I2=I2,est=est,foc=foc,en=en,coh=c)
        line.append(f"{cb}: foc {foc:.3f} en {en:.4f} run {np.abs(est[:,2]-t[:,2]).mean():.2f} tt {np.abs(est[:,2]*2800/cb-t[:,3]).mean():.2f} coh {c:.3f}")
    np.savez(out/f'{i}.npz', **{f'I2_{cb}':V[cb]['I2'] for cb in cbs})
    print(i, ' | '.join(line), flush=True)
