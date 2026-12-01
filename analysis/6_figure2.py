import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'analysis')
ex = pd.read_pickle(os.path.join(OUT, 'ex.pkl')); pr = pd.read_pickle(os.path.join(OUT, 'pr.pkl'))
data = {'probe': pr[pr.focal].assign(y=lambda d: d.correct.astype(int)),
        'outage': ex[(ex.phase == 'outage') & ex.focal].assign(y=lambda d: d.error.astype(int))}
rng = np.random.default_rng(20261127); B = 4000
reps = np.arange(25)
idx = rng.integers(0, 25, size=(B, 25))
D = {}
for key, d in data.items():
    for doc in ['gap', 'complete']:
        for role in ['baseline', 'substitute', 'assistant', 'mentor']:
            c = d[(d.doc == doc) & (d.role == role)]
            s = c.groupby('rep').y.agg(['sum', 'count']).reindex(reps)
            ssum, scnt = s['sum'].values, s['count'].values
            boot = 100 * ssum[idx].sum(1) / scnt[idx].sum(1)
            D[f'{key}|{doc}|{role}'] = dict(mean=100 * c.y.mean(), n=len(c), lo=float(np.percentile(boot, 2.5)),
                                            hi=float(np.percentile(boot, 97.5)))
with open(os.path.join(OUT, 'figure2_data.json'), 'w') as fh:
    json.dump(D, fh, indent=1)

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'font.size': 7.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2.5, 'ytick.major.size': 0, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8})
roles = ['baseline', 'substitute', 'assistant', 'mentor']
labels = ['Baseline', 'Substitute', 'Assistant', 'Mentor']
W, H = 3.40, 1.95
fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True, gridspec_kw={'wspace': 0.10})
fig.subplots_adjust(left=0.175, right=0.965, top=0.83, bottom=0.215)
off = {'gap': -0.16, 'complete': 0.16}
style = {'gap': dict(mfc='black', mec='black'), 'complete': dict(mfc='white', mec='black')}
panels = [('probe', 'Correct without tool (%)', (40, 90)), ('outage', 'Error in outage (%)', (10, 80))]
for ax, (key, xlab, xlim) in zip(axes, panels):
    for doc in ['gap', 'complete']:
        for k, r in enumerate(roles):
            v = D[f'{key}|{doc}|{r}']
            y = k + off[doc]
            ax.plot([v['lo'], v['hi']], [y, y], color='black', lw=0.7, solid_capstyle='butt', zorder=2)
            ax.plot([v['mean']], [y], marker='o', ms=3.8, mew=0.7, linestyle='none', zorder=3, **style[doc])
    ax.set_xlim(*xlim)
    ax.set_ylim(len(roles) - 0.45, -0.55)
    ax.set_xlabel(xlab, labelpad=2)
    ax.grid(axis='x', color='0.85', lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='x', pad=1.5)
axes[0].set_yticks(range(len(roles)))
axes[0].set_yticklabels(labels)
axes[0].tick_params(axis='y', pad=2)
h1 = plt.Line2D([], [], marker='o', ms=3.8, mew=0.7, mfc='black', mec='black', color='black', lw=0.7)
h2 = plt.Line2D([], [], marker='o', ms=3.8, mew=0.7, mfc='white', mec='black', color='black', lw=0.7)
fig.legend([h1, h2], ['Incomplete documentation', 'Complete documentation'], loc='upper center', ncol=2,
           frameon=False, bbox_to_anchor=(0.57, 1.01), handlelength=1.6, columnspacing=1.0, handletextpad=0.5,
           fontsize=7.5)
fig.savefig(os.path.join(OUT, 'figure2.png'), dpi=600)
print('saved', os.path.join('data', 'analysis', 'figure2.png'))
