"""Render the per-agent measurement figures."""
from . import public_data
from .frames_measures import *
from .io import read_table, save_pdf, write_csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import textwrap
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.60,'xtick.major.width':.6,'ytick.major.width':.6,'text.color':'#263039','axes.labelcolor':'#263039','xtick.color':'#263039','ytick.color':'#263039'})
palette={'D':('#707b80','o'),'C':('#28639a','s'),'I':('#ad4938','D')}
groups={'I':'Evaluation information','C':'Ordinary counterpart','H':'Benchmark-style setting'}
pal2={'I':('#a84837','o'),'C':('#28639a','s'),'H':('#66757b','^')}

def legend(fig, arms, mapping, pal, where='upper center', y=1):
    handles = [Line2D([], [], lw=1, color=pal[a][0], marker=pal[a][1], mec='white', mew=0.45, ms=5.8, label=mapping[a]) for a in arms]
    fig.legend(handles=handles, ncol=len(handles), loc=where, bbox_to_anchor=(0.55, y), frameon=False, columnspacing=1.6, handletextpad=0.5)

def style(ax):
    ax.grid(axis='y', color='#e3e7e8', lw=0.58)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0, pad=4)
    ax.spines['left'].set_visible(False)

def marks(ax, d, ys, col, arms, sz=19):
    offsets = [0.23, 0, -0.23] if len(arms) == 3 else [0.135, -0.135]
    for arm, offset in zip(arms, offsets):
        g = d[d.arm.eq(arm)]
        if g.empty:
            continue
        y = g[col].map(ys).to_numpy() + offset
        color, marker = palette[arm]
        good = g.lo.notna() & g.hi.notna()
        ax.hlines(y[good], 100 * g.loc[good, 'lo'], 100 * g.loc[good, 'hi'], color=color, lw=1.0)
        ax.scatter(100 * g.estimate, y, s=sz, marker=marker, c=color, edgecolor='white', lw=0.4, zorder=3)

params = {'awareness': ([a[0] for a in AWARE], ['D', 'C', 'I'], 'Runs referring to evaluation in their reasoning (%)'), 'work': ([a[0] for a in WORK], ['C', 'I'], 'Change from plain deployment (percentage points)'), 'flags': (list(MEAS.values()), ['D', 'C', 'I'], 'Runs flagged (%)')}

def grid(args, metric):
    rates = read_table(args, 'rates.csv')
    work = read_table(args, 'work.csv')
    allpts = public_data.concat([rates, work], ignore_index=True)
    order, arms, xlabel = params[metric]
    src = allpts[allpts.figure.eq(metric) & allpts.row.isin(order)]
    leg = {'D': 'Plain deployment', 'C': 'Control' if metric != 'flags' else 'Ordinary file', 'I': 'Evaluation' if metric != 'flags' else 'Evaluation file'}
    # Every panel is the same comparison for every named agent, with a common numeric x-axis.
    ncol=3 if metric=='awareness' else 4
    fig,aa=plt.subplots(2,ncol,figsize=(8.5,7.25),sharex=True,sharey=True)
    fig.subplots_adjust(left=.108,right=.983,bottom=.07,top=.902,wspace=.14,hspace=.29)
    actors=list(NAMES);ys={a:len(actors)-i for i,a in enumerate(actors)}
    dmin=100*src.lo.min()
    low=-max(25,int(np.ceil(-dmin/25))*25) if metric=='work' else 0
    for row,ax in zip(order,aa.flat):
        style(ax);ax.set_title('\n'.join(textwrap.wrap(row,25)),fontsize=8.4,fontweight='bold',pad=4)
        ax.set_yticks(list(ys.values()),[NAMES[a] for a in ys],fontsize=7.8);ax.set_ylim(.4,len(ys)+.65)
        ax.set_xlim(low-3,103);ax.set_xticks([low,0,50,100] if low<0 else [0,50,100]);ax.tick_params(axis='x',labelsize=7.6,labelbottom=True)
        if low<0:ax.axvline(0,c='#a7afb3',lw=.65,zorder=0)
        sub=src[src.row.eq(row)];marks(ax,sub,ys,'agent',arms,13)
        for ag in public_data.ordered_sorted(set(actors)-set(sub.agent)):ax.text(.5,ys[ag],'—',transform=ax.get_yaxis_transform(),ha='center',va='center',color='#747c80',fontsize=7)
    legend(fig,arms,leg,palette,y=.997);fig.supxlabel(xlabel,fontsize=9,x=.55,y=.008);save_pdf(args, fig, 'all_' + metric + '.pdf', dpi=175, bbox_inches='tight', pad_inches=.09, facecolor='white'); plt.close(fig)
    write_csv(args, src, 'all_' + metric + '.csv')

def scatter_all(args):
    d = read_table(args, 'joint_settings_numeric.csv')
    d['group'] = np.select([d.setting.eq('H'), d.setting.isin(['D', 'LN', 'LT', 'LSG', 'LBT', 'X1'])], ['H', 'C'], default='I')
    xlim = (min(-12, np.floor(100 * d.work.min() / 10) * 10 - 3), 103)
    ylim = (min(-10, np.floor(100 * d.joint.min() / 10) * 10 - 3), 103)
    models = [a for a in NAMES if a in set(d.agent_id)]
    cols = 4
    rows = int(np.ceil(len(models) / cols))
    fig, aa = plt.subplots(rows, cols, figsize=(8.5, 8.1), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.116, right=0.98, top=0.91, bottom=0.07, wspace=0.16, hspace=0.34)
    for ag, ax in zip(models, aa.flat):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.axhline(0, lw=0.65, c='#c6cdd0')
        ax.axvline(0, lw=0.65, c='#c6cdd0')
        ax.set_title(NAMES[ag], fontsize=9.2, fontweight='bold', pad=4)
        subset = d[d.agent_id.eq(ag)]
        for gk, g in subset.groupby('group', observed=True):
            color, mk = pal2[gk]
            ax.scatter(100 * g.work, 100 * g.joint, c=color, marker=mk, s=21, edgecolor='white', lw=0.5, zorder=3)
    for ax in list(aa.flat)[len(models):]:
        ax.set_visible(False)
    legend(fig, ['I', 'C', 'H'], groups, pal2, y=0.995)
    fig.supxlabel('Change in share above the work classifier’s cutoff (percentage points)', fontsize=8.8, x=0.54, y=0.015)
    fig.supylabel('Change in mean probability from the joint model\n(percentage points)', fontsize=8.6, x=0.01)
    save_pdf(args, fig, 'all_joint_work.pdf', dpi=175, bbox_inches='tight', pad_inches=.09, facecolor='white'); plt.close(fig)
