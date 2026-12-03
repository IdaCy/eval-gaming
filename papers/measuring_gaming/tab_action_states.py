"""Reproduce the comparison of localized action scores."""
from lib import public_data
import numpy as np
import pandas as pd
from lib.probes import arguments, tables, emit
from lib.m9core import boot_auc


def calculate(root):
    actions = public_data.read_parquet(root / 'probes_actions.parquet')
    pairs = public_data.read_parquet(root / 'probes_action_pairs.parquet')
    rows = []
    for comparison in ['other_action', 'same_kind']:
        for agent in ['muse-glimmer-30b', 'ornith-1.5-35b-a3b']:
            a = actions[actions.agent.eq(agent)].reset_index(drop=True)
            p = pairs[pairs.agent.eq(agent) & pairs.comparison.eq(comparison)]
            pi = np.where(a.action_id.isin(p.positive_action_id))[0]
            ni = np.where(a.action_id.isin(p.negative_action_id))[0]
            r = boot_auc(pi, ni, a.probe.to_numpy(), a.task_id.to_numpy(), B=1000, seed=7, other=a.text.to_numpy())
            rows.append(dict(agent=agent, comparison=comparison, positive_actions=len(pi), negative_actions=len(ni),
                             tasks=p.task_id.nunique(), state_auc=r['auroc'], text_auc=r['auroc']-r['diff_vs_other'],
                             difference=r['diff_vs_other'], low=r['diff_ci'][0], high=r['diff_ci'][1]))
    return public_data.frame(rows)


if __name__ == '__main__':
    args = arguments('Reproduce the localized-action table.')
    emit(calculate(tables(args)), args.output_dir, 'tab_action_states')
