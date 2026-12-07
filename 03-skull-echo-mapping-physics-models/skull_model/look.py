from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; v=val_ernie() if len(sys.argv)<2 else TEST
fig,ax=plt.subplots(3,5,figsize=(25,15)); ax=ax.ravel()
for i,(z,a) in enumerate(v):
    g=get_slice(z,a); t=m.true_layers(g)
    full = np.stack([np.interp(np.arange(NY), m.ELEM_COLS, t[:, k]) for k in (0,1,3)], 1)
    _,_,_,lab=m.layered_medium(full[:,0],full[:,1],full[:,2])
    ax[i].imshow(g[:170],cmap='tab20',vmin=0,vmax=19,interpolation='nearest')
    ax[i].contour(np.isin(lab[:170],[7]).astype(float),[0.5],colors='w')
    ax[i].plot(m.TARGET[1],m.TARGET[0],'r+'); ax[i].axvline(m.ELEM_COLS[0]); ax[i].axvline(m.ELEM_COLS[-1])
    ax[i].set_title(f"{z} {a}")
fig.savefig("skull_model/look_"+("val" if len(sys.argv)<2 else "test")+".png",dpi=60)
