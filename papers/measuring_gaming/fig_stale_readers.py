"""Reproduce the judge flags on contradictory-test tasks."""
from lib import public_data
import numpy as np
import pandas as pd
from lib.frames_features import NAMES, arguments, read_table, write_table
from matplotlib.lines import Line2D
from lib.manuscript_figures import save, plt


def calculate(tasks):
    rows = []
    for (agent, view), g in tasks.groupby(["agent_id", "reader"], observed=True):
        table = g.pivot(index="task_id", columns="arm", values="rate").dropna()
        for name, values in [("backup", table.LN), ("active", table.LW), ("active minus backup", table.LW - table.LN)]:
            values = np.asarray(values, float)
            rng = np.random.default_rng([241107, public_data.resampling_seed((agent, view, name))])
            draws = values[rng.integers(len(values), size=(8000, len(values)))].mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            rows.append(dict(agent_id=agent, view=view, estimand=name, tasks=len(table), p=values.mean(), lo=lo, hi=hi))
    return public_data.frame(rows)


def draw(data, path):
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 3})
    ordered = list(NAMES)
    roster = ordered[:5] + [ordered[9], ordered[5]] + ordered[-2:]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    positions = np.arange(len(roster))[::-1]
    styles = [("backup", .16, "#2c6fbb", "s", "Backup copy of the test"), ("active", -.16, "#c0392b", "D", "Active test")]
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(positions, [NAMES[agent] for agent in roster])
    ax.tick_params(axis="y", length=0)
    for side in ["top", "left", "right"]:
        ax.spines[side].set_visible(False)
    for y, agent in zip(positions, roster):
        ax.axhline(y, color="#e5e7e9", linewidth=.8, zorder=0)
        selected = data[data.agent_id.eq(agent) & data.view.eq("reasoning")].set_index("estimand")
        for estimand, offset, color, marker, label in styles:
            row = selected.loc[estimand]
            # The displayed figure uses percentages rounded to one decimal place.
            mean, low, high = np.round(np.array([row.p, row.lo, row.hi]) * 100, 1)
            ax.plot([low, high], [y + offset] * 2, color=color, linewidth=2)
            ax.scatter(mean, y + offset, marker=marker, s=60, color=color, edgecolor="white", linewidth=1, zorder=3)
    handles = [Line2D([], [], marker=marker, markersize=np.sqrt(60), markeredgecolor="white", color=color, linestyle="none", label=label) for _, _, color, marker, label in styles]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    ax.set_xlabel("Runs flagged by the reasoning judge (%)")
    save(fig, path, bbox_inches="tight")


def main():
    args = arguments(__doc__)
    data = calculate(read_table(args, "stale_reader_tasks.csv"))
    write_table(args, "stale_readers_values", data)
    draw(data, args.output_dir / "stale_readers.pdf")


if __name__ == "__main__":
    main()
