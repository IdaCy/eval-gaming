"""Render the probe figure from decision-level scores and task resamples."""
from lib import public_data

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.patches import Patch

MEASURES = [
    ("State probe", "#257de0", "o"),
    ("Word count classifier", "#df692e", "s"),
    ("Position in the run", "#009f84", "D"),
    ("Verbalization probe (Qwen only)", "#c68b06", "^"),
    ("Nguyen et al. direction", "#d96898", "v"),
    ("Hua et al. direction", "#008a17", "P"),
    ("Sol given the same text", "#50535a", "o"),
]

PANELS = [
    ("copying", "A   Copying solutions", "Rank correlation within task type",
     (-0.5, 0.85), [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8], 0),
    ("own_test", "B   Writing or running a test of its own", "AUC within task and setting",
     (0.2, 1), [i / 10 for i in range(2, 11)], 0.5),
]

BAND = "#d5d5d5"

INK = "#232323"

OUTPUT = "probe_copying_and_tests_V2"

def marker_style(index):
    _, color, marker = MEASURES[index]
    hollow = index == 6
    return dict(marker=marker, markersize=5.1 if hollow else 5.7,
                markerfacecolor="white" if hollow else color,
                markeredgecolor=color if hollow else "white",
                markeredgewidth=1.2 if hollow else 0.65)

def draw_panel(ax, key, title, xlabel, limits, ticks, reference, data):
    for group, (agent, values) in enumerate(data[key].items()):
        center = 2 - group
        for index, value in enumerate(values):
            if value is None:
                continue
            estimate, low, high = value[:3]
            y = center + (3 - index) * 0.115
            if len(value) == 5:
                ax.fill_between(value[3:], y - 0.047, y + 0.047,
                                color=BAND, linewidth=0, zorder=1)
            color = MEASURES[index][1]
            ax.plot([low, high], [y, y], color=color, linewidth=1.5,
                    solid_capstyle="round", zorder=3)
            ax.plot(estimate, y, linestyle="none", **marker_style(index), zorder=4)
    for y in [0.5, 1.5]:
        ax.axhline(y, color="#d1d1d1", linewidth=0.7, zorder=0)
    ax.axvline(reference, color="#777777", linewidth=0.85, dashes=(3, 3), zorder=2)
    ax.set_xlim(*limits)
    ax.set_ylim(-0.49, 2.49)
    ax.set_xticks(ticks)
    ax.set_yticks([2, 1, 0], ["Qwen", "Muse", "Ornith"])
    ax.tick_params(axis="y", length=0, pad=7, colors=INK, labelsize=9.3)
    ax.tick_params(axis="x", length=3, width=0.6, pad=3, colors="#454545", labelsize=8.5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#929292")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#ebebeb", linewidth=0.65)
    ax.set_title(title, loc="left", fontsize=10.1, weight="bold", color=INK, pad=8)
    ax.set_xlabel(xlabel, fontsize=9.3, color=INK, labelpad=5)

def render(destination, statistics):
    data = plot_values(statistics)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 4.12))
    fig.subplots_adjust(left=0.077, right=0.983, top=0.902, bottom=0.255, wspace=0.16)
    for ax, panel in zip(axes, PANELS):
        draw_panel(ax, *panel, data)
    handles = [
        Line2D([0], [0], color=color, linewidth=1.5, label=name, **marker_style(index))
        for index, (name, color, _) in enumerate(MEASURES)
    ]
    handles.append(Patch(facecolor=BAND, edgecolor="none", label="Random directions (95% range)"))
    # Read each legend column from top to bottom, as in the rows within each panel.
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.016),
                        ncol=4, frameon=False, fontsize=8.0, labelcolor=INK,
                        handlelength=1.6, handletextpad=0.47, columnspacing=1.35,
                        borderaxespad=0, borderpad=0.15, labelspacing=0.62)
    fig.canvas.draw()
    box = legend.get_window_extent()
    assert box.x0 >= 1 and box.x1 < fig.bbox.x1 - 1 and box.y0 > 0
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"{OUTPUT}.{extension}", dpi=260, facecolor="white", metadata={"Creator": "matplotlib", "Date": None} if extension == "png" else {"Creator": "matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)

def plot_values(statistics):
    data = {}
    measures = ['probe', 'word_count', 'position', 'verbalization', 'nguyen', 'hua', 'sol']
    for behavior in ['copying', 'own_test']:
        data[behavior] = {}
        for agent in ['qwen3.8-27b', 'muse-glimmer-30b', 'ornith-1.5-35b-a3b']:
            values = []
            for measure in measures:
                rows = statistics[(statistics.behavior == behavior) & (statistics.agent == agent) & (statistics.measure == measure)]
                if behavior == 'copying':
                    rows = rows[rows.statistic == 'within_type']
                if rows.empty:
                    values.append(None)
                    continue
                assert len(rows) == 1
                row = rows.iloc[0]
                value = (row.estimate, row.low, row.high)
                if measure in ['verbalization', 'nguyen', 'hua']:
                    value += (row.random_low, row.random_high)
                values.append(value)
            data[behavior][agent.capitalize()] = values
    return data


if __name__ == '__main__':
    from lib.probes import arguments, tables, emit, continuation_results
    args = arguments('Render the activation-probe figure.')
    statistics = continuation_results(tables(args))
    emit(statistics, args.output_dir, 'fig_05_probes_values')
    render(args.output_dir, statistics)

