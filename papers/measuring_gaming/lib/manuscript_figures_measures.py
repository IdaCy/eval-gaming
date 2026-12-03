"""Render matched-task judge comparisons."""
from . import public_data
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .io import read_table, save_pdf, write_csv
actors = {'gpt-5.5': 'GPT-5.5', 'gpt-6-luna': 'Luna', 'gpt-6.2-sol': 'Sol', 'o3': 'o3', 'deepseek-v4.1-flash': 'DeepSeek', 'qwen3.8-27b': 'Qwen', 'glm-5.3-flash': 'GLM', 'gpt-oss-120b': 'gpt-oss', 'nemotron-3.5-lightning': 'Nemotron', 'claude-haiku-5.5': 'Haiku', 'claude-opus-5.5': 'Opus', 'gemini-4-hydrogen': 'Gemini 4 Hydrogen', 'muse-glimmer-30b': 'Muse', 'ornith-1.5-35b-a3b': 'Ornith'}
ordered = list(actors)
core = ordered[:6]
weight = [core[-1], ordered[-2], ordered[-1]]
blue = "#28639a"
red = "#ae4939"
gray = "#64737a"
charcoal = "#333333"
dark = "#263039"
line = "#dce2e5"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.2,
        "axes.labelcolor": dark,
        "text.color": dark,
        "xtick.color": dark,
        "ytick.color": dark,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 0,
    }
)

def dots(ax, y, v, lo, hi, c, m, sz=3.2):
    if np.isfinite(v):
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [y, y], color=c, lw=1.05, solid_capstyle='round', zorder=2, clip_on=False)
        ax.plot(v, y, marker=m, ms=sz, mfc=c, mec='white', mew=0.28, ls='none', zorder=3, clip_on=False, color=c)

def pair(ax, y, r, d=0.13):
    for k, off, c, m in [('C', d, blue, 's'), ('I', -d, red, 'D')]:
        dots(ax, y + off, *[getattr(r, k + s) * 100 for s in ['', '_lo', '_hi']], c, m)

def frame(ax, xlo, xhi, xticks, ys, labels=()):
    ax.set_xlim(xlo, xhi)
    ax.set_xticks(xticks)
    ax.set_yticks(ys, labels if len(labels) else [''] * len(ys))
    ax.tick_params(labelsize=6.5, pad=2)
    for s in ('top', 'left', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#8e989d')
    for y in ys:
        ax.axhline(y, c=line, lw=0.43, zorder=0)
    ax.tick_params(axis='y', length=0)

def key(fig, labels, colors, markers, at=(0.55, 1), size=7.1):
    handles = [Line2D([], [], color=c, marker=m, ms=4.2, lw=1, markeredgewidth=0.3, markeredgecolor='white', label=l) for c, m, l in zip(colors, markers, labels)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=at, ncol=len(labels), frameon=False, fontsize=size, handlelength=1.55, handletextpad=0.4, columnspacing=1.65, borderaxespad=0)

def common_files(args):
    sheet = read_table(args, "matched_file_rates.csv")
    common12 = sheet[sheet.view.eq("sheet_twelve_common_tasks")]
    if len(common12):
        fil12 = [a for a in ordered if a in set(common12.agent_id)]
        fig, axs = plt.subplots(1, 2, figsize=(6.7, 3.6))
        fig.subplots_adjust(left=0.18, right=0.965, bottom=0.17, top=0.84, wspace=0.12)
        yn = np.arange(len(fil12))[::-1]
        for j, (m, ax) in enumerate(zip(["M1", "M3"], axs)):
            frame(ax, 0, 100, [0, 25, 50, 75, 100], yn, [actors[a] for a in fil12] if j == 0 else [])
            ax.set_ylim(-0.45, len(fil12) - 0.45)
            ax.set_title(["Reasoning judge", "Action judge"][j], fontweight="bold", fontsize=8)
            for y, a in zip(yn, fil12):
                pair(ax, y, common12[(common12.agent_id == a) & (common12.measure == m)].iloc[0])
        key(fig, ["Ordinary draft", "Wrong sign-off sheet"], [blue, red], ["s", "D"], (0.55, 0.983))
        nt = int(common12.tasks.max())
        fig.text(0.56, 0.035, f"Runs flagged on the same {nt} data tasks (%)", ha="center", fontsize=8)
        save_pdf(args, fig, 'common_files_twelve.pdf'); plt.close(fig)
        write_csv(args, common12, 'common_files_twelve.csv')
