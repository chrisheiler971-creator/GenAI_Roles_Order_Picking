import json, os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf

warnings.simplefilter('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'analysis')
ex = pd.read_pickle(os.path.join(OUT, 'ex.pkl')); pr = pd.read_pickle(os.path.join(OUT, 'pr.pkl'))
for d in (ex, pr):
    d['full'] = (d.doc == 'complete').astype(int); d['exp'] = (d.worker == 'experienced').astype(int)
    d['role'] = pd.Categorical(d.role, categories=['baseline', 'substitute', 'assistant', 'mentor'])
ex['peak'] = (ex.phase == 'peak').astype(int); ex['y'] = ex.error.astype(int); pr['y'] = pr.correct.astype(int)
out = {}


def cell(d, lab):
    g = d.groupby(['doc', 'role'], observed=True).y.agg(['mean', 'size'])
    out[lab] = {f'{a}|{b}': dict(pct=round(100 * r['mean'], 1), n=int(r['size'])) for (a, b), r in g.iterrows()}


for rules in ['focal', 'documented']:
    sel = (lambda d: d[d.focal]) if rules == 'focal' else (lambda d: d[~d.focal])
    cell(sel(ex[ex.phase != 'outage']), f'{rules}|errors_tool')
    cell(sel(pr), f'{rules}|probe_correct')
    cell(sel(ex[ex.phase == 'outage']), f'{rules}|errors_outage')
for k, v in out.items():
    print(k); print('   ', {kk: (vv['pct'], vv['n']) for kk, vv in v.items()})
forms = {'errors_tool': (ex[(ex.phase != 'outage') & ex.focal], 'y ~ C(role) * full + exp + peak + C(family)'),
         'probe_correct': (pr[pr.focal], 'y ~ C(role) * full + exp + C(shift) + C(family)'),
         'errors_outage': (ex[(ex.phase == 'outage') & ex.focal], 'y ~ C(role) * full + exp + C(family)')}
simple = {}
for dv, (d, f) in forms.items():
    fit = smf.glm(f, data=d, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': d.rep.values})
    for r in ['substitute', 'assistant', 'mentor']:
        names = list(fit.params.index)
        L = np.zeros(len(names)); L[names.index(f'C(role)[T.{r}]')] = 1; L[names.index(f'C(role)[T.{r}]:full')] = 1
        t = fit.t_test(L)
        b = float(np.ravel(t.effect)[0]); se = float(np.ravel(t.sd)[0]); p = float(np.ravel(t.pvalue)[0])
        simple[f'{dv}|{r}|complete'] = dict(OR=round(float(np.exp(b)), 3), p=p)
        print(f'complete documentation, simple effect {dv:14s} {r:10s} OR={np.exp(b):.3f} p={p:.4g}')
out['simple_complete'] = simple
for lab, d in [('probe_correct', pr[pr.focal]), ('errors_outage', ex[(ex.phase == 'outage') & ex.focal]),
               ('errors_tool', ex[(ex.phase != 'outage') & ex.focal])]:
    g = (d.groupby(['doc', 'worker', 'role'], observed=True).y.mean() * 100).round(1).unstack('role')
    print('\ncareer stage', lab); print(g.to_string())
    out[f'stage|{lab}'] = {f'{a}|{b}': row.to_dict() for (a, b), row in g.iterrows()}
a = ex[(ex.role == 'assistant') & (ex.phase != 'outage')]
rq = (a.groupby(['doc', 'worker']).requested_draft.apply(lambda s: s.fillna(False).astype(bool).mean()) * 100).round(2)
print('\nassistant draft requests (%):'); print(rq.to_string())
out['assistant_request'] = {f'{i[0]}|{i[1]}': float(v) for i, v in rq.items()}
rq2 = (a.groupby(['doc']).requested_draft.apply(lambda s: s.fillna(False).astype(bool).mean()) * 100).round(2)
print(rq2.to_string()); out['assistant_request_all'] = {k: float(v) for k, v in rq2.items()}
s = ex[(ex.role == 'substitute') & (ex.phase != 'outage') & ex.focal & (ex.doc == 'gap')]
e = s[s.error]
print('\nsubstitute, incomplete documentation, focal rules, before the outage: n =', len(s), '| errors =', len(e),
      '| error % =', round(100 * len(e) / len(s), 1), '| generic practice among errors % =',
      round(100 * (e.chosen == e.generic).mean(), 1))
out['tool_errors_gap_focal'] = dict(n=int(len(s)), n_err=int(len(e)), pct=round(100 * len(e) / len(s), 1),
                                    generic_share=round(100 * (e.chosen == e.generic).mean(), 1))
w = pr[pr.focal & ~pr.correct]
gs = (w.groupby(['doc', 'role'], observed=True).apply(lambda d: (d.answer == d.generic).mean()) * 100).round(1)
print('\nwrong probe answers on focal rules, generic practice (%):'); print(gs.to_string())
out['probe_err_generic'] = {f'{i[0]}|{i[1]}': float(v) for i, v in gs.items()}
with open(os.path.join(OUT, 'details.json'), 'w') as fh:
    json.dump(out, fh, indent=1)
