import numpy as np
from common import m, BONE, AR


def true_peq(g, cols=None):
    """phase-equivalent one-layer bone thickness (skull_model definition) per element, over the first bone run"""
    cols = m.ELEM_COLS if cols is None else cols
    out = []
    for c in cols:
        col = g[AR:, c]; isb = np.isin(col, BONE); fb = np.argmax(isb); run_ = isb[fb:]
        end = np.argmax(~run_) if (~run_).any() else len(run_)
        cs = np.array([m.PROPS[k][0] for k in col[fb:fb + end]], float)
        out.append((0.3 * (1 / cs - 1 / 1530)).sum() / (1 / 2800 - 1 / 1530))
    return np.array(out)
