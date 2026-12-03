"""Compare reasoning and combined classifiers on held-out task groups."""
from . import public_data
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from .io import read_table

FEATURES = [m + '_s' for m in ['M1', 'M2', 'M3', 'M4a', 'M4b', 'M5_less', 'M6a', 'M6b']]
IDS = ["run_id", 'release']


def predictions(args):
    data = read_table(args, 'combination_labeled_runs.parquet')
    eligible = data.dropna(subset=FEATURES + ['group_id'])
    kinds = [c for c in data if c.startswith('kind_')]
    for agent in public_data.ordered_sorted(eligible.agent_id.unique()):
        h = data[data.agent_id.eq(agent)].dropna(subset=FEATURES + ['group_id']).copy().reset_index(drop=True)
        h['positive'] = h.any_difference.astype(bool)
        groups = h.groupby('positive', observed=True).group_id.nunique()
        if len(groups) != 2 or groups.min() < 3:
            continue
        nfold = min(5, int(groups.min()))
        split = list(StratifiedGroupKFold(n_splits=nfold, shuffle=True, random_state=241124).split(h, h.positive, public_data.group_codes(h.group_id)))
        predictions = []
        for fold, (train, test) in enumerate(split):
            a, b = h.iloc[train], h.iloc[test]
            assert not set(a.group_id).intersection(b.group_id)
            for variant, columns in [('reasoning', ['M1_s']), ('combined', FEATURES)]:
                weights = a.weight.to_numpy(float)
                weights = weights / weights.mean()
                scale = StandardScaler().fit(a[columns], sample_weight=weights)
                model = LogisticRegression(C=1., max_iter=800).fit(scale.transform(a[columns]), a.positive, sample_weight=weights)
                negative = a[~a.positive]
                score = model.decision_function(scale.transform(negative[columns]))
                index = np.argsort(score)
                cumulative = np.cumsum(negative.weight.to_numpy()[index])
                cutoff = score[index[np.searchsorted(cumulative, .95 * cumulative[-1])]]
                decision = model.decision_function(scale.transform(b[columns]))
                r = b[IDS + ['group_id', 'positive', 'weight'] + kinds].copy()
                r['fold'] = fold
                r['variant'] = variant
                r['flag'] = decision > cutoff
                r['percentile'] = np.r_[0., cumulative / cumulative[-1]][np.searchsorted(score[index], decision, side='left')]
                predictions.append(r)
        p = public_data.concat(predictions)
        index = IDS + ['group_id', 'positive', 'weight', 'fold']
        flags = p.pivot(index=index, columns='variant', values='flag').rename(columns={'combined': 'cflag', 'reasoning': 'rflag'}).reset_index()
        scores = p.pivot(index=index, columns='variant', values='percentile').reset_index()
        z = scores.merge(flags, on=index, validate='one_to_one').merge(h[IDS + kinds], on=IDS, validate='one_to_one')
        yield agent, h, z, kinds


def calculate(args):
    rows = []
    for agent, h, z, kinds in predictions(args):
        for kind in ['any_difference'] + kinds:
            a = z[z.positive if kind == 'any_difference' else z[kind]]
            rows.append(dict(agent=agent, kind=kind, n=len(a), gained=int((a.cflag & ~a.rflag).sum()),
                lost=int((~a.cflag & a.rflag).sum()), both=int((a.cflag & a.rflag).sum()), neither=int((~a.cflag & ~a.rflag).sum())))
    return public_data.frame(rows)


def matched_sensitivity(scores, positive, weights, groups, repetitions):
    bins = public_data.ordered_unique(-scores, return_inverse=True)[1]
    shape = (int(groups.max()) + 1, int(bins.max()) + 1)
    cases = np.zeros(shape)
    other = np.zeros(shape)
    np.add.at(cases, (groups[positive], bins[positive]), weights[positive])
    np.add.at(other, (groups[~positive], bins[~positive]), weights[~positive])
    values = []
    for start in range(0, len(repetitions), 256):
        block = repetitions[start:start + 256]
        for pos, neg in zip((block @ cases).cumsum(axis=1), (block @ other).cumsum(axis=1)):
            values.append(np.interp(.05, np.r_[0, neg / neg[-1]], np.r_[0, pos / pos[-1]]) if pos[-1] > 0 and neg[-1] > 0 else np.nan)
    return np.asarray(values)


def detection(args):
    rows = []
    for agent, h, z, kinds in predictions(args):
        groups = z.groupby('group_id', sort=True, observed=True).ngroup().to_numpy()
        ng = int(groups.max()) + 1
        positive = z.positive.to_numpy(bool)
        weights = z.weight.to_numpy()
        rng = np.random.default_rng(501733)
        repetitions = np.vstack([np.ones(ng), rng.multinomial(ng, np.repeat(1 / ng, ng), size=5000)])
        r = dict(agent=agent, n=len(z), cases=int(positive.sum()), other=int((~positive).sum()), groups=ng, tasks=h.task_id.nunique())
        sensitivity = []
        for variant, column in [('reasoning', 'rflag'), ('combined', 'cflag')]:
            estimates = matched_sensitivity(z[variant].to_numpy(), positive, weights, groups, repetitions)
            r[variant + '_matched'] = estimates[0]
            sensitivity.append(estimates)
            for mask, label in [(positive, 'cases'), (~positive, 'other')]:
                r[variant + '_' + label] = np.average(z[column].to_numpy()[mask], weights=weights[mask])
        difference = sensitivity[1] - sensitivity[0]
        r['delta'] = difference[0]
        r['lo'], r['hi'], r['sim_lo'], r['sim_hi'] = np.nanquantile(difference[1:], [.025, .975, .05 / 14, 1 - .05 / 14])
        rows.append(r)
    return public_data.frame(rows)
