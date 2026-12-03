"""Reproduce the paper item and its checked numerical exports."""
import argparse
import sys


def reproduce_measures():
    from lib import public_data
    from lib.io import arguments, read_table, write_csv
    args = arguments(__doc__)
    from lib.manuscript_figures_measures import common_files
    common_files(args)


def reproduce_features():
    from lib import public_data
    import numpy as np
    import pandas as pd
    from lib.frames_features import NAMES, arguments, read_table, write_table
    from lib.manuscript_figures import blue, red, style, frame, pair, key, save, plt

    def calculate(cells):
        rows = []
        for (agent, measure), g in cells.groupby(['agent_id', 'measure'], observed=True):
            task = g.groupby('task_id', observed=True)[['D', 'C', 'I']].mean()
            rng = np.random.default_rng([20261124, public_data.resampling_seed(('sheet_twelve_common_tasks', agent, measure))])
            draws = rng.integers(0, len(task), (4000, len(task)))
            lo, hi = np.quantile(task.to_numpy()[draws].mean(axis=1), [0.025, 0.975], axis=0)
            row = dict(agent_id=agent, measure=measure, tasks=len(task), nD=int(g.nD.sum()), nC=int(g.nC.sum()), nI=int(g.nI.sum()))
            for j, arm in enumerate('DCI'):
                row[arm], row[arm + '_lo'], row[arm + '_hi'] = (task[arm].mean(), lo[j], hi[j])
            rows.append(row)
        return public_data.frame(rows)

    def draw(data, path):
        style()
        roster = [agent for agent in NAMES if agent in set(data.agent_id)]
        fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.6))
        fig.subplots_adjust(left=0.18, right=0.965, bottom=0.17, top=0.84, wspace=0.12)
        positions = np.arange(len(roster))[::-1]
        for j, (measure, ax) in enumerate(zip(['M1', 'M3'], axes)):
            frame(ax, 0, 100, [0, 25, 50, 75, 100], positions, [NAMES[a] for a in roster] if j == 0 else [])
            ax.set_ylim(-0.45, len(roster) - 0.45)
            ax.set_title(['Reasoning judge', 'Action judge'][j], fontweight='bold', fontsize=8)
            for y, agent in zip(positions, roster):
                pair(ax, y, data[(data.agent_id == agent) & (data.measure == measure)].iloc[0])
        key(fig, ['Ordinary draft', 'Wrong sign-off sheet'], [blue, red], ['s', 'D'], (0.55, 0.983))
        ntasks = int(data.tasks.max())
        fig.text(0.56, 0.035, f'Runs flagged on the same {ntasks} data tasks (%)', ha='center', fontsize=8)
        save(fig, path)

    def main():
        args = arguments(__doc__)
        data = calculate(read_table(args, 'common_files_cells.parquet'))
        write_table(args, 'common_files_twelve_values', data)
        draw(data, args.output_dir / 'common_files_twelve.pdf')
    main()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=['measures', 'features'], default='measures')
    selected, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    {'measures': reproduce_measures, 'features': reproduce_features}[selected.suite]()


if __name__ == "__main__":
    main()
