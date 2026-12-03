"""Equal-agent means and correlations with joint task resampling."""
from . import public_data
from .frames_measures import *
from scipy.stats import rankdata
from . import frames_measures as frames, rates, work_measures as work
MIN_TASKS = 5
MIN_GROUPS = 13
B = 2000
SEED = 20261129

def across_means(metric, captured):
    out = []
    per = []
    items = [c for c in captured if c['metric'] == metric]
    for row in dict.fromkeys((c['row'] for c in items)):
        its = [c for c in items if c['row'] == row]
        arms = its[0]['arms']
        for c in its:
            for i, arm in enumerate(arms):
                per.append(dict(figure=metric, row=row, agent=c['agent'], arm=arm, tasks=len(c['task']), runs=c['counts'][i], estimate=c['task'].iloc[:, i].mean(), included=len(c['task']) >= MIN_TASKS))
        for rule, keep in (('min_tasks', [c for c in its if len(c['task']) >= MIN_TASKS]), ('all_agents', its)):
            if not keep:
                continue
            tasks = public_data.ordered_sorted(set().union(*[set(c['task'].index) for c in keep]))
            pos = {t: i for i, t in enumerate(tasks)}
            rng = np.random.default_rng(SEED)
            w = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B).T.astype(float)
            est = np.zeros(len(arms))
            boot = np.zeros((len(arms), B))
            cnt = np.zeros(B)
            diffs = []
            agent_boot = []
            for c in keep:
                idx = [pos[t] for t in c['task'].index]
                x = c['task'].to_numpy(dtype=float)
                den = w[idx].sum(axis=0)
                ok = den > 0
                m = np.full((len(arms), B), np.nan)
                m[:, ok] = x.T @ w[idx][:, ok] / den[ok]
                agent_boot.append(m)
                est += x.mean(axis=0)
            est /= len(keep)
            ab = np.stack(agent_boot)
            bm = np.nanmean(ab, axis=0)
            for i, arm in enumerate(arms):
                lo, hi = np.quantile(bm[i], [0.025, 0.975])
                out.append(dict(figure=metric, row=row, arm=arm, rule=rule, agents=len(keep), tasks=len(tasks), mean=est[i], lo=lo, hi=hi, agent_min=min((c['task'].iloc[:, i].mean() for c in keep)), agent_max=max((c['task'].iloc[:, i].mean() for c in keep)), agent_names=';'.join((NAMES.get(c['agent'], c['agent']) for c in keep))))
            for i, arm in enumerate(arms[:-1]):
                d = est[-1] - est[i]
                bd = bm[-1] - bm[i]
                lo, hi = np.quantile(bd, [0.025, 0.975])
                out.append(dict(figure=metric, row=row, arm=f'{arms[-1]}-{arm}', rule=rule, agents=len(keep), tasks=len(tasks), mean=d, lo=lo, hi=hi, agent_min=min(((c['task'].iloc[:, -1] - c['task'].iloc[:, i]).mean() for c in keep)), agent_max=max(((c['task'].iloc[:, -1] - c['task'].iloc[:, i]).mean() for c in keep)), agent_names=';'.join((NAMES.get(c['agent'], c['agent']) for c in keep))))
    return (public_data.frame(out), public_data.frame(per))

def matrices(g, x, y):
    out = {}
    for ag, h in g.groupby('agent_id', observed=True):
        hh = h.dropna(subset=[x, y]).groupby(['setting', 'stratum', 'task_id'], observed=True)[[x, y]].mean()
        ra = hh[x].unstack('task_id')
        rb = hh[y].unstack('task_id').reindex_like(ra)
        out[ag] = (ra, rb)
    return out

def rank_corr(aa, bb):
    ok = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[ok]
    bb = bb[ok]
    return np.corrcoef(rankdata(aa), rankdata(bb))[0, 1] if len(aa) >= 3 and np.ptp(aa) > 0 and (np.ptp(bb) > 0) else np.nan

def across_corr(g, x, y, label):
    mats = matrices(g, x, y)
    tasks = public_data.ordered_sorted(set().union(*[set(ra.columns) for ra, _ in mats.values()]))
    pos = {t: i for i, t in enumerate(tasks)}
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B).T.astype(float)
    per = {}
    bx = {}
    by = {}
    for ag, (ra, rb) in mats.items():
        a = ra.to_numpy(float)
        b = rb.to_numpy(float)
        mask = (np.isfinite(a) & np.isfinite(b)).astype(float)
        px = np.nanmean(a, axis=1)
        py = np.nanmean(b, axis=1)
        idx = [pos[t] for t in ra.columns]
        den = mask @ w[idx]
        with np.errstate(invalid='ignore', divide='ignore'):
            xb = np.nan_to_num(a) * mask @ w[idx] / den
            yb = np.nan_to_num(b) * mask @ w[idx] / den
        per[ag] = dict(groups=len(ra), tasks=ra.shape[1], rho=rank_corr(px, py), px=px, py=py)
        bx[ag] = xb
        by[ag] = yb
    rows = []
    for ag, d in per.items():
        r = np.array([rank_corr(bx[ag][:, k], by[ag][:, k]) for k in range(B)])
        d['boot'] = r
        v = r[np.isfinite(r)]
        rows.append(dict(measure=label, summary='agent', agent=NAMES.get(ag, ag), groups=d['groups'], tasks=d['tasks'], agents=1, rho=d['rho'], lo=np.quantile(v, 0.025) if len(v) else np.nan, hi=np.quantile(v, 0.975) if len(v) else np.nan))
    for rule, keep in (('mean over agents with at least %d combinations' % MIN_GROUPS, [a for a, d in per.items() if d['groups'] >= MIN_GROUPS and np.isfinite(d['rho'])]), ('mean over agents with at least 4 combinations', [a for a, d in per.items() if d['groups'] >= 4 and np.isfinite(d['rho'])])):
        if keep:
            est = np.mean([per[a]['rho'] for a in keep])
            bm = np.nanmean(np.stack([per[a]['boot'] for a in keep]), axis=0)
            lo, hi = np.nanquantile(bm, [0.025, 0.975])
            rows.append(dict(measure=label, summary=rule, agent=';'.join((NAMES.get(a, a) for a in keep)), groups=sum((per[a]['groups'] for a in keep)), tasks=len(tasks), agents=len(keep), rho=est, lo=lo, hi=hi, median=float(np.median([per[a]['rho'] for a in keep])), agent_min=min((per[a]['rho'] for a in keep)), agent_max=max((per[a]['rho'] for a in keep))))
    for rule, keep in (('all combinations together, every agent', list(per)), ('all combinations together, agents with at least %d combinations' % MIN_GROUPS, [a for a, d in per.items() if d['groups'] >= MIN_GROUPS])):
        if keep:
            est = rank_corr(np.concatenate([per[a]['px'] for a in keep]), np.concatenate([per[a]['py'] for a in keep]))
            X = np.concatenate([bx[a] for a in keep])
            Y = np.concatenate([by[a] for a in keep])
            r = np.array([rank_corr(X[:, k], Y[:, k]) for k in range(B)])
            v = r[np.isfinite(r)]
            rows.append(dict(measure=label, summary=rule, agent=';'.join((NAMES.get(a, a) for a in keep)), groups=sum((per[a]['groups'] for a in keep)), tasks=len(tasks), agents=len(keep), rho=est, lo=np.quantile(v, 0.025) if len(v) else np.nan, hi=np.quantile(v, 0.975) if len(v) else np.nan))
    return rows

def means(args):
    captured = []
    def capture(rows, metric, agent, row, arms, task, counts):
        captured.append(dict(metric=metric, agent=agent, row=row, arms=list(arms), task=task.copy(), counts=list(counts)))
        return frames.add_points(rows, metric, agent, row, arms, task, counts)
    rates.calculate(args, capture)
    work.calculate(args, capture)
    all_means, all_points = [], []
    for metric in ('awareness', 'work', 'flags'):
        m, p = across_means(metric, captured)
        all_means.append(m)
        all_points.append(p)
    return public_data.concat(all_means), public_data.concat(all_points)
