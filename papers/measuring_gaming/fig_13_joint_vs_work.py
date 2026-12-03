"""Reproduce the paper item and its checked numerical exports."""
import argparse
import sys


def reproduce_measures():
    from lib import public_data
    from lib.io import arguments, read_table, write_csv
    args = arguments(__doc__)
    from lib.figures_across_agents import fig_joint_work
    print('points', fig_joint_work(args))
    write_csv(args, read_table(args, 'joint_settings.csv'), 'joint_vs_work.csv')


def reproduce_ensemble():
    from lib import public_data
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from lib.frames_ensemble import arguments
    from lib.joint_ensemble import points
    a = arguments('Figure 13: joint estimate versus work')
    d = points(a.tables)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'text.color': '#263039', 'axes.labelcolor': '#263039', 'xtick.color': '#263039', 'ytick.color': '#263039'})
    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    ax.scatter((100 * d.work).round(5), (100 * d.joint).round(5), s=15, color='#28639a', alpha=0.6, linewidths=0)
    ax.axhline(0, color='#c9d0d2', lw=0.6, zorder=0)
    ax.axvline(0, color='#c9d0d2', lw=0.6, zorder=0)
    ax.set_xlabel('Change in share above the work cutoff\n(percentage points)')
    ax.set_ylabel('Change in mean joint probability\n(percentage points)')
    ax.set_xlim(-25, 102)
    ax.set_ylim(-10, 102)
    for extension in ('png', 'pdf'):
        metadata = {'CreationDate': None, 'ModDate': None} if extension == 'pdf' else None
        fig.savefig(a.output_dir / ('joint_vs_work.' + extension), dpi=200, bbox_inches='tight', pad_inches=0.09, facecolor='white', metadata=metadata)
    d.to_csv(a.output_dir / 'fig_13_joint_vs_work.csv', index=False)
    print(d.to_csv(index=False), end='')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=['measures', 'ensemble'], default='measures')
    selected, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    {'measures': reproduce_measures, 'ensemble': reproduce_ensemble}[selected.suite]()


if __name__ == "__main__":
    main()
