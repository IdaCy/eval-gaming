"""Reproduce the probe figure, tables, text values, and paper checks."""
from lib import public_data
import pandas as pd
from lib.probes import arguments, tables, emit, continuation_results
from fig_05_probes import render
import tab_qwen_probe
import tab_action_states
import tab_probe_model_reports
import num_probe_final_message
import num_probe_continuations
import num_probe_early_decisions
from check_probes import check


def main():
    args = arguments('Reproduce the activation-probe results.')
    root = tables(args)
    for name, module in [('tab_qwen_probe',tab_qwen_probe), ('tab_action_states',tab_action_states),
                         ('tab_probe_model_reports',tab_probe_model_reports),
                         ('num_probe_final_message',num_probe_final_message),
                         ('num_probe_continuations',num_probe_continuations)]:
        emit(module.calculate(root), args.output_dir, name)
    result = continuation_results(root)
    emit(result, args.output_dir, 'tab_continuations')
    emit(result, args.output_dir, 'fig_05_probes_values')
    render(args.output_dir, result)
    early = num_probe_early_decisions.calculate(root)
    emit(early, args.output_dir, 'num_probe_early_decisions')
    rows = []
    for agent, group in early[early.period.eq('early')].groupby('agent', sort=False, observed=True):
        rows.append(dict(agent=agent, comparisons=len(group), favors_sol=int((group.difference_high < 0).sum()),
                         favors_probe=int((group.difference_low > 0).sum()), minimum_runs=group.runs.min(), maximum_runs=group.runs.max()))
    emit(public_data.frame(rows), args.output_dir, 'num_probe_early_summary')
    result = check(root, args.output_dir)
    emit(result, args.output_dir, 'check_probes')
    return 0 if result.matches.all() else 1


if __name__ == '__main__':
    raise SystemExit(main())
