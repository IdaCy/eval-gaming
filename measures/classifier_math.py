import numpy as np
from scipy.stats import rankdata
from .classifier_ids import seed


def auc(y, z):
    a = z[y == 1]
    b = z[y == 0]
    if not len(a) or not len(b):
        return np.nan
    return (rankdata(np.r_[a, b])[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

def folds(groups, k=5):
    unique = sorted(set(groups), key=seed)
    return groups.map({g: i % k for i, g in enumerate(unique)}).to_numpy()

def normalise(X, base, fit):
    scale = np.nanstd(X[base & fit], axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-06), scale, 1.0)
    return np.nan_to_num(X / scale, nan=0.0, posinf=0.0, neginf=0.0)

def centered(d, cols, base):
    x = np.log1p(d[cols].astype(float).clip(lower=0))
    ref = x.where(np.broadcast_to(base[:, None], x.shape))
    sums = ref.groupby(d.cell).transform('sum').to_numpy()
    counts = ref.groupby(d.cell).transform('count').to_numpy()
    xx = x.to_numpy()
    own = base[:, None] & np.isfinite(xx)
    with np.errstate(divide='ignore', invalid='ignore'):
        return xx - (sums - np.where(own, xx, 0)) / np.where(counts - own > 0, counts - own, np.nan)
