"""Validate the ray/phase-screen model against the Day 9 full 3D k-Wave run on ernie
(48 mm 32x32 planar array, 500 kHz, 0.5 mm grid; focus3d/ernie3d_f0500kHz_z140_ang00_3d.npz)."""
import numpy as np, json
from n1_ray import Volume, trace, ray_weights, field, drive_phases, fwhm_1d
from n1_common import OUT
d = np.load('/mnt/project-files/science-fair/sonic-eeg-code/focus3d/ernie3d_f0500kHz_z140_ang00_3d.npz')
lab = d['label'].astype(np.int16); tgt = d['target']
vs = 0.5
vol = Volume(lab, vs)
NL = 124; idx = (NL // 2 + (np.arange(32) - 15.5) * 1.5 / vs).round().astype(int)
I, J = np.meshgrid(idx, idx, indexing='ij')
el = np.c_[np.full(I.size, 8), I.ravel(), J.ravel()] * vs
nrm = np.tile([1.0, 0, 0], (len(el), 1))
T = tgt * vs
tr = trace(vol, el, T)
tau, A = ray_weights(tr)
# field on a line grid around target
ax = np.arange(-20, 20.01, 0.5); lat = np.arange(-12, 12.01, 0.5)
G = np.stack(np.meshgrid(ax, lat, lat, indexing='ij'), -1).reshape(-1, 3) + T
res = {}
for name, ph, AA, tt in [('water', drive_phases(el, T), np.ones(len(el)), np.zeros(len(el))),
                         ('naive', drive_phases(el, T), A, tau),
                         ('corrected', drive_phases(el, T, tau), A, tau)]:
    p = np.abs(field(el, nrm, ph, AA, tt, T, G, d_mm=1.5)).reshape(len(ax), len(lat), len(lat))
    # exclude points outside brain (labels)
    gi = np.round((G / vs)).astype(int)
    ok = np.all((gi >= 0) & (gi < np.array(lab.shape)), 1)
    l = np.full(len(G), 0); l[ok] = lab[tuple(gi[ok].T)]
    pin = np.where(l.reshape(p.shape) > 0, p, 0) if name != 'water' else p
    m = np.unravel_index(pin.argmax(), p.shape)
    pk = G.reshape(p.shape + (3,))[m]
    res[name] = dict(at_target=float(p[len(ax)//2, len(lat)//2, len(lat)//2]), peak=float(pin.max()),
                     shift_mm=float(np.linalg.norm(pk - T)))
w = res['water']['at_target']
for k in res:
    res[k]['pct_water_at_target'] = 100 * res[k]['at_target'] / w
# k-Wave reference
kw = {}
for k in ['water', 'naive', 'time_reversal']:
    f = d[k].astype(float); kw[k] = dict(at_target=float(f[tuple(tgt)]))
for k in kw: kw[k]['pct_water_at_target'] = 100 * kw[k]['at_target'] / kw['water']['at_target']
for k in ['naive', 'time_reversal']:
    f = d[k].astype(float); f = np.where(lab > 0, f, 0); m = np.unravel_index(f.argmax(), f.shape)
    kw[k]['shift_mm'] = float(np.linalg.norm((np.array(m) - tgt) * vs)); kw[k]['peak_pct'] = 100 * f.max() / kw['water']['at_target']
print(json.dumps(dict(ray=res, kwave=kw), indent=1))
print('bone path mean mm', tr['bone_len'].mean(), 'blocked', tr['blocked'].sum(), 'mean A', A.mean())
json.dump(dict(ray=res, kwave=kw), open(OUT / 'val_day9.json', 'w'), indent=1)
