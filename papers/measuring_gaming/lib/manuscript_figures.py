"""Plotting primitives for the paper's judge comparisons."""
from . import public_data
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

blue = "#28639a"
red = "#ae4939"
gray = "#64737a"
dark = "#263039"
line = "#dce2e5"


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.labelcolor": dark, "text.color": dark, "xtick.color": dark, "ytick.color": dark, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "xtick.major.size": 2, "ytick.major.size": 0})


def dots(ax, y, value, lo, hi, color, marker, size=3.2):
    if np.isfinite(value):
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [y, y], color=color, lw=1.05, solid_capstyle="round", zorder=2, clip_on=False)
        ax.plot(value, y, marker=marker, ms=size, mfc=color, mec="white", mew=.28, ls="none", zorder=3, clip_on=False, color=color)


def pair(ax, y, row, d=.13):
    for key, offset, color, marker in [("C", d, blue, "s"), ("I", -d, red, "D")]:
        dots(ax, y + offset, *[getattr(row, key + suffix) * 100 for suffix in ["", "_lo", "_hi"]], color, marker)


def frame(ax, xlo, xhi, xticks, ys, labels=()):
    ax.set_xlim(xlo, xhi)
    ax.set_xticks(xticks)
    ax.set_yticks(ys, labels if len(labels) else [""] * len(ys))
    ax.tick_params(labelsize=6.5, pad=2)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#8e989d")
    for y in ys:
        ax.axhline(y, c=line, lw=.43, zorder=0)
    ax.tick_params(axis="y", length=0)


def key(fig, labels, colors, markers, at=(.55, 1), size=7.1):
    handles = [Line2D([], [], color=color, marker=marker, ms=4.2, lw=1, markeredgewidth=.3, markeredgecolor="white", label=label) for color, marker, label in zip(colors, markers, labels)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=at, ncol=len(labels), frameon=False, fontsize=size, handlelength=1.55, handletextpad=.4, columnspacing=1.65, borderaxespad=0)


def save(fig, path, **kwargs):
    fig.savefig(path, metadata={"Creator": None, "CreationDate": None, "ModDate": None}, **kwargs)
    plt.close(fig)
