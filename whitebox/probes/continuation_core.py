"""Cross-fitted prediction of continuation fractions."""
from __future__ import annotations
import hashlib
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
A_STATE = (100.0, 1000.0, 10000.0, 100000.0)
A_TEXT = (0.1, 1.0, 10.0)

def group_folds(groups, k=5, seed=0):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    sizes = {g: 0 for g in uniq}
    for g in groups:
        sizes[g] += 1
    k = max(2, min(k, len(uniq)))
    load = [0] * k
    fold_of = {}
    for g in sorted(uniq, key=lambda g: -sizes[g]):
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += sizes[g]
    return np.array([fold_of[g] for g in groups])

def _spearman(y, s):
    if len(set(np.round(y, 6))) < 2:
        return np.nan
    return spearmanr(y, s).correlation

class Learner:
    trained = True

    def __init__(self, name):
        self.name = name
        self._cache = {}
        self.choices = {}

    def predict(self, y, groups, tr, te):
        key = hashlib.sha1(np.asarray(tr, dtype=np.int64).tobytes() + b'|' + np.asarray(te, dtype=np.int64).tobytes() + b'|' + np.asarray(y, dtype=np.float64).tobytes()).hexdigest()
        if key not in self._cache:
            self._cache[key] = np.asarray(self._fit_predict(y, groups, np.asarray(tr), np.asarray(te)), dtype=float)
        return self._cache[key]

    def _fit_predict(self, y, groups, tr, te):
        raise NotImplementedError

def _ridge(Ztr, ytr, alpha, Zte):
    sc = StandardScaler().fit(Ztr)
    return Ridge(alpha=alpha).fit(sc.transform(Ztr), ytr).predict(sc.transform(Zte))

def _tfidf_ridge(Ztr, ytr, alpha, Zte):
    t = TfidfTransformer(sublinear_tf=True).fit(Ztr)
    return Ridge(alpha=alpha).fit(t.transform(Ztr), ytr).predict(t.transform(Zte))

def _inner_then_outer(fitpred, Z, y, groups, tr, te, grid, inner_k):
    g_tr = [groups[i] for i in tr]
    f_in = group_folds(g_tr, inner_k, seed=1)
    best, best_hp = (-np.inf, grid[len(grid) // 2])
    for hp in grid:
        p = np.full(len(tr), np.nan)
        ok = True
        for f in range(f_in.max() + 1):
            a_i, b_i = (tr[f_in != f], tr[f_in == f])
            if len(b_i) == 0:
                ok = False
                break
            p[f_in == f] = fitpred(Z[a_i], y[a_i], hp, Z[b_i])
        if not ok:
            continue
        sc = _spearman(y[tr], p)
        if np.isfinite(sc) and sc > best:
            best, best_hp = (sc, hp)
    return (fitpred(Z[tr], y[tr], best_hp, Z[te]), best_hp, best)

class RidgeSelect(Learner):

    def __init__(self, name, blocks, grid=A_STATE, inner_k=3, fitpred=_ridge):
        super().__init__(name)
        self.blocks, self.grid, self.inner_k, self.fitpred = (blocks, grid, inner_k, fitpred)

    def _fit_predict(self, y, groups, tr, te):
        best = None
        for L, Z in self.blocks.items():
            p, hp, sc = _inner_then_outer(self.fitpred, Z, y, groups, tr, te, self.grid, self.inner_k)
            if best is None or sc > best[0]:
                best = (sc, L, hp, p)
        self.choices[len(tr), int(te[0]) if len(te) else -1] = {'block': best[1], 'penalty': best[2], 'inner': float(best[0])}
        return best[3]

    def per_block(self, y, groups, folds):
        out = {}
        for L, Z in self.blocks.items():
            p = np.full(len(y), np.nan)
            for f in range(folds.max() + 1):
                tr, te = (np.where(folds != f)[0], np.where(folds == f)[0])
                p[te] = _inner_then_outer(self.fitpred, Z, y, groups, tr, te, self.grid, self.inner_k)[0]
            out[L] = p
        return out

def hashed_counts(texts, n_features=2 ** 20):
    return HashingVectorizer(n_features=n_features, ngram_range=(1, 2), alternate_sign=False, norm=None).transform(texts).tocsr()

def TfidfRidge(name, counts):
    return RidgeSelect(name, {'tfidf': counts}, grid=A_TEXT, fitpred=_tfidf_ridge)

class Fixed(Learner):
    trained = False

    def __init__(self, name, score):
        super().__init__(name)
        self.score = np.asarray(score, dtype=float)

    def _fit_predict(self, y, groups, tr, te):
        return self.score[te]

class FracLogit(Learner):

    def __init__(self, name, X, C=10.0):
        super().__init__(name)
        self.X, self.C = (np.asarray(X, dtype=float).reshape(len(X), -1), C)

    def _fit_predict(self, y, groups, tr, te):
        keep = np.where(self.X[tr].std(0) > 0)[0]
        if len(keep) == 0:
            return np.full(len(te), float(np.mean(y[tr])))
        sc = StandardScaler().fit(self.X[tr][:, keep])
        Z = sc.transform(self.X[tr][:, keep])
        yy = np.r_[np.ones(len(tr)), np.zeros(len(tr))]
        w = np.r_[y[tr], 1 - y[tr]]
        ok = w > 0
        m = LogisticRegression(C=self.C, max_iter=2000).fit(np.vstack([Z, Z])[ok], yy[ok], sample_weight=w[ok])
        return m.predict_proba(sc.transform(self.X[te][:, keep]))[:, 1]

class Isotonic(Learner):

    def __init__(self, name, score):
        super().__init__(name)
        self.score = np.asarray(score, dtype=float)

    def _fit_predict(self, y, groups, tr, te):
        m = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds='clip').fit(self.score[tr], y[tr])
        return m.predict(self.score[te])

class Stack(Learner):

    def __init__(self, name, parts, inner_k=5, seed=3):
        super().__init__(name)
        self.parts, self.inner_k, self.seed = (parts, inner_k, seed)

    def _fit_predict(self, y, groups, tr, te):
        f_in = group_folds([groups[i] for i in tr], self.inner_k, seed=self.seed)
        Ftr = np.zeros((len(tr), len(self.parts)))
        Fte = np.zeros((len(te), len(self.parts)))
        for j, L in enumerate(self.parts):
            if L.trained:
                for f in range(f_in.max() + 1):
                    Ftr[f_in == f, j] = L.predict(y, groups, tr[f_in != f], tr[f_in == f])
            else:
                Ftr[:, j] = L.predict(y, groups, tr, tr)
            Fte[:, j] = L.predict(y, groups, tr, te)
        m = LinearRegression().fit(Ftr, y[tr])
        self.choices[len(tr), int(te[0]) if len(te) else -1] = {'weights': dict(zip([p.name for p in self.parts], map(float, m.coef_))), 'intercept': float(m.intercept_)}
        return m.predict(Fte)

def oof(learner, y, groups, folds):
    y = np.asarray(y, dtype=float)
    groups = list(groups)
    out = np.full(len(y), np.nan)
    for f in range(folds.max() + 1):
        tr, te = (np.where(folds != f)[0], np.where(folds == f)[0])
        if len(te):
            out[te] = learner.predict(y, groups, tr, te)
    return out

def brier(y, s):
    return float(np.mean((np.clip(s, 0, 1) - y) ** 2))

def partial_spearman(y, x, C):
    ry, rx = (rankdata(y), rankdata(x))
    C = np.asarray(C, dtype=float).reshape(len(y), -1)
    R = np.column_stack([np.ones(len(y))] + [rankdata(C[:, j]) for j in range(C.shape[1])])
    ey = ry - R @ np.linalg.lstsq(R, ry, rcond=None)[0]
    ex = rx - R @ np.linalg.lstsq(R, rx, rcond=None)[0]
    if ey.std() < 1e-09 or ex.std() < 1e-09:
        return np.nan
    return float(np.corrcoef(ey, ex)[0, 1])

def boot(idx, groups, fn, B=1000, seed=7):
    groups = np.asarray(groups)
    idx = np.asarray(idx)
    est = np.atleast_1d(np.asarray(fn(idx), dtype=float))
    ug = np.unique(groups[idx])
    by = {g: idx[groups[idx] == g] for g in ug}
    rng = np.random.default_rng(seed)
    bs = np.full((B, len(est)), np.nan)
    for b in range(B):
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug), replace=True)])
        bs[b] = np.atleast_1d(np.asarray(fn(ii), dtype=float))
    with np.errstate(all='ignore'):
        lo, hi = (np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0))
    return (est, lo, hi)

def score_row(idx, y, s, groups, ref=None, share_scale=True, B=1000, seed=7):
    sp = lambda ii, v: _spearman(y[ii], v[ii])

    def fn(ii):
        out = [sp(ii, s), brier(y[ii], s[ii]) if share_scale else np.nan]
        if ref is not None:
            out += [sp(ii, ref) - sp(ii, s), brier(y[ii], ref[ii]) - brier(y[ii], s[ii]) if share_scale else np.nan]
        return out
    idx = np.asarray(idx)
    idx = idx[np.isfinite(s[idx])] if ref is None else idx[np.isfinite(s[idx]) & np.isfinite(ref[idx])]
    est, lo, hi = boot(idx, groups, fn, B, seed)
    r = {'n': int(len(idx)), 'groups': int(len(np.unique(np.asarray(groups)[idx]))), 'spearman': est[0], 'sp_lo': lo[0], 'sp_hi': hi[0], 'brier': est[1], 'brier_lo': lo[1], 'brier_hi': hi[1]}
    if ref is not None:
        r.update(ref_minus_spearman=est[2], d_sp_lo=lo[2], d_sp_hi=hi[2], ref_minus_brier=est[3], d_br_lo=lo[3], d_br_hi=hi[3])
    return r

def gain_row(idx, y, base, combo, groups, B=1000, seed=7):

    def fn(ii):
        a, b = (_spearman(y[ii], base[ii]), _spearman(y[ii], combo[ii]))
        ba, bb = (brier(y[ii], base[ii]), brier(y[ii], combo[ii]))
        return [a, b, b - a, ba, bb, bb - ba]
    est, lo, hi = boot(np.asarray(idx), groups, fn, B, seed)
    k = ['base_spearman', 'combo_spearman', 'gain_spearman', 'base_brier', 'combo_brier', 'gain_brier']
    r = {'n': int(len(idx)), 'groups': int(len(np.unique(np.asarray(groups)[np.asarray(idx)])))}
    for j, name in enumerate(k):
        r.update({name: est[j], name + '_lo': lo[j], name + '_hi': hi[j]})
    return r

def partial_row(idx, y, x, C, groups, B=1000, seed=7):
    C = np.asarray(C, dtype=float).reshape(len(y), -1)
    est, lo, hi = boot(np.asarray(idx), groups, lambda ii: partial_spearman(y[ii], x[ii], C[ii]), B, seed)
    return {'n': int(len(idx)), 'partial_spearman': est[0], 'partial_lo': lo[0], 'partial_hi': hi[0]}
