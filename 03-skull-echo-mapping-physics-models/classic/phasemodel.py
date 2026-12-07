"""est (d0, d1, d2eq) -> medium -> 500 kHz Helmholtz phases. cb: bone speed used in the model; thickness scaled so that
the vertical bone travel time stays d2eq/2800 (what the echoes measure)."""
from core import *
import helm


def medium_est(est, cb=2800.0, scale=True):
    d2 = est[:, 2] * (cb / 2800.0 if scale else 1.0)
    full = [np.interp(np.arange(NY), m.ELEM_COLS, x) for x in (est[:, 0], est[:, 1], d2)]
    c, r, a, _ = m.layered_medium(*full, cbone=cb)
    return c, r, a


def phases_est(est, cb=2800.0, scale=True):
    return helm.phases(*medium_est(est, cb, scale))[0]
