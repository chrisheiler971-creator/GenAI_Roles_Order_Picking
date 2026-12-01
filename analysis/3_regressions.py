import json, os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.simplefilter('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'analysis')
ex = pd.read_pickle(os.path.join(OUT, 'ex.pkl')); pr = pd.read_pickle(os.path.join(OUT, 'pr.pkl'))
ex['full'] = (ex.doc == 'complete').astype(int); pr['full'] = (pr.doc == 'complete').astype(int)
ex['exp'] = (ex.worker == 'experienced').astype(int); pr['exp'] = (pr.worker == 'experienced').astype(int)
ex['peak'] = (ex.phase == 'peak').astype(int)
ex['y'] = ex.error.astype(int); pr['y'] = pr.correct.astype(int)
for d in (ex, pr):
    d['role'] = pd.Categorical(d.role, categories=['baseline', 'substitute', 'assistant', 'mentor'])
samples = {
    'DV1_errors_tool': (ex[(ex.phase != 'outage')], 'y ~ C(role) {inter} full + exp + peak + C(family)'),
    'DV2_probe_correct': (pr, 'y ~ C(role) {inter} full + exp + C(shift) + C(family)'),
    'DV3_errors_outage': (ex[(ex.phase == 'outage')], 'y ~ C(role) {inter} full + exp + C(family)'),
}
res = {}
names = {'C(role)[T.substitute]': 'Substitute', 'C(role)[T.assistant]': 'Assistant', 'C(role)[T.mentor]': 'Mentor',
         'full': 'Complete documentation', 'C(role)[T.substitute]:full': 'Substitute x complete',
         'C(role)[T.assistant]:full': 'Assistant x complete', 'C(role)[T.mentor]:full': 'Mentor x complete',
         'exp': 'Experienced'}
for rules in ['focal', 'documented']:
    for dv, (d, f) in samples.items():
        dd = d[d.focal] if rules == 'focal' else d[~d.focal]
        for m, inter in [('M1', '+'), ('M2', '*')]:
            fit = smf.glm(f.format(inter=inter), data=dd, family=sm.families.Binomial()).fit(
                cov_type='cluster', cov_kwds={'groups': dd.rep.values})
            out = {}
            for k, lab in names.items():
                if k in fit.params:
                    b, se, p = fit.params[k], fit.bse[k], fit.pvalues[k]
                    out[lab] = dict(OR=float(np.exp(b)), SE=float(np.exp(b) * se), p=float(p), b=float(b), se_b=float(se))
            inter_keys = [k for k in fit.params.index if ':full' in k]
            if inter_keys:
                pv = [fit.pvalues[k] for k in inter_keys]
                adj = multipletests(pv, method='holm')[1]
                for k, a in zip(inter_keys, adj):
                    out[names[k]]['p_holm_inter'] = float(a)
            role_keys = [k for k in fit.params.index if k.startswith('C(role)') and ':' not in k]
            adj = multipletests([fit.pvalues[k] for k in role_keys], method='holm')[1]
            for k, a in zip(role_keys, adj):
                out[names[k]]['p_holm_role'] = float(a)
            out['_N'] = int(fit.nobs); out['_AIC'] = float(fit.aic); out['_clusters'] = int(dd.rep.nunique())
            res[f'{rules}|{dv}|{m}'] = out
with open(os.path.join(OUT, 'models.json'), 'w') as fh:
    json.dump(res, fh, indent=1)


def star(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


for key, out in res.items():
    print('=====', key, '| N =', out['_N'], '| AIC =', round(out['_AIC'], 2), '| clusters =', out['_clusters'])
    for lab, v in out.items():
        if lab.startswith('_'):
            continue
        extra = ''
        if 'p_holm_inter' in v:
            extra += f" holm_inter={v['p_holm_inter']:.4f}"
        if 'p_holm_role' in v:
            extra += f" holm_role={v['p_holm_role']:.4f}"
        print(f"  {lab:26s} OR={v['OR']:.3f}{star(v['p']):3s} ({v['SE']:.3f})  p={v['p']:.4g}{extra}")
