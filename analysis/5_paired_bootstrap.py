import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'analysis')
ex = pd.read_pickle(os.path.join(OUT, 'ex.pkl')); pr = pd.read_pickle(os.path.join(OUT, 'pr.pkl'))
mp = pd.read_pickle(os.path.join(OUT, 'memprobe.pkl'))
P = pr[pr.focal].assign(y=lambda d: d.correct.astype(int))
O = ex[(ex.phase == 'outage') & ex.focal].assign(y=lambda d: (~d.correct.astype(bool)).astype(int))
reps = np.arange(25); B = 4000; SEED = 20261201
idx = np.random.default_rng(SEED).integers(0, 25, size=(B, 25))


def sums(d, doc, role):
    return d[(d.doc == doc) & (d.role == role)].groupby('rep').y.agg(['sum', 'count']).reindex(reps, fill_value=0)


def share(s):
    return 100 * s['sum'].values[idx].sum(1) / s['count'].values[idx].sum(1)


def pt(s):
    return 100 * s['sum'].sum() / s['count'].sum()


def gaps(d, role='substitute'):
    r = {}
    bs = {}
    for doc in ['gap', 'complete']:
        a, b = sums(d, doc, role), sums(d, doc, 'baseline')
        bs[doc] = share(a) - share(b)
        r[doc] = dict(diff=pt(a) - pt(b), lo=float(np.percentile(bs[doc], 2.5)), hi=float(np.percentile(bs[doc], 97.5)),
                      share=pt(a), base=pt(b), n=int(a['count'].sum()))
    ch = bs['complete'] - bs['gap']
    r['change'] = dict(diff=r['complete']['diff'] - r['gap']['diff'], lo=float(np.percentile(ch, 2.5)),
                       hi=float(np.percentile(ch, 97.5)))
    return r


out = {'seed': SEED, 'B': B}
out['probe'] = gaps(P)
out['outage'] = gaps(O)
out['probe_to40'] = gaps(P[P['shift'] <= 40])
out['probe_45'] = gaps(P[P['shift'] == 45])
st = {}
for w in ['novice', 'experienced']:
    for r in ['baseline', 'substitute']:
        c = P[(P.doc == 'gap') & (P.role == r) & (P.worker == w)]
        a, b = c[c['shift'] == 5], c[(c['shift'] >= 15) & (c['shift'] <= 40)]
        st[f'{w}|{r}'] = dict(s5=100 * a.y.mean(), n5=len(a), s15_40=100 * b.y.mean(), n15_40=len(b),
                              occasions={int(s): round(100 * v, 1) for s, v in c.groupby('shift').y.mean().items()})
out['stage'] = st
m = mp[(mp.doc == 'gap') & mp.focal]
out['mech'] = {f'{r}|{cat}': dict(pct=100 * g.correct.mean(), n=len(g)) for (r, cat), g in m.groupby(['role', 'cat'])}
sub = m[m.role == 'substitute']
wo = sub[sub.cat == 'wrong only']
out['mech_wrong_only_share'] = 100 * len(wo) / len(sub)
out['mech_wrong_only_all_tool_notes'] = 100 * wo.all_tool_notes.mean()
out['mech_wrong_only_any_wrong_tool_note'] = 100 * wo.any_wrong_tool_note.mean()
with open(os.path.join(OUT, 'paired.json'), 'w') as fh:
    json.dump(out, fh, indent=1)
for k in ['probe', 'outage', 'probe_to40', 'probe_45']:
    for doc in ['gap', 'complete', 'change']:
        v = out[k][doc]
        print(f"{k:11s} {doc:9s} {v['diff']:+7.2f} [{v['lo']:+7.2f}, {v['hi']:+7.2f}]"
              + (f"  n per cell {v['n']}  ({v['share']:.2f} vs {v['base']:.2f})" if 'n' in v else ''))
for k, v in st.items():
    print('stage', k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'occasions'})
for k, v in out['mech'].items():
    print('memory', k, round(v['pct'], 2), v['n'])
print('wrong only, share of probes:', round(out['mech_wrong_only_share'], 2),
      '| all entries tool notes:', round(out['mech_wrong_only_all_tool_notes'], 2),
      '| at least one wrong tool note:', round(out['mech_wrong_only_any_wrong_tool_note'], 2))
