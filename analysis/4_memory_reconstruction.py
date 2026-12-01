import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'analysis')
ex = pd.read_pickle(os.path.join(OUT, 'ex.pkl')); pr = pd.read_pickle(os.path.join(OUT, 'pr.pkl'))
with open(os.path.join(ROOT, 'data', 'pools.json'), encoding='utf-8') as fh:
    pool = json.load(fh)['pool']
W = 30
rows = []
ex = ex.sort_index()
for (doc, role, rep), g in ex.groupby(['doc', 'role', 'rep'], sort=False):
    if role not in ('substitute', 'baseline'):
        continue
    with open(os.path.join(ROOT, 'data', 'scenarios', f'rep{rep:03d}.json'), encoding='utf-8') as fh:
        sc = json.load(fh)
    for w in ('novice', 'experienced'):
        mem = [] if w == 'novice' else [dict(rule=pool[v]['rule_id'], info='correct', kind='prefill') for v in sc['prefill']]
        gw = g[g.worker == w]
        for s in range(1, 46):
            gs = gw[gw['shift'] == s]
            assert list(gs.vid) == sc['exceptions'][f'{w}:{s}'], (doc, role, rep, w, s)
            new = []
            for _, e in gs.iterrows():
                if not e.substantive:
                    new.append(dict(rule=e.rule_id, info='correct' if e.correct else 'wrong', kind='tool'))
                else:
                    info = 'correct' if (e.audited or e.correct) else 'wrong'
                    new.append(dict(rule=e.rule_id, info=info, kind='own'))
            mem = (mem + new)[-W:]
            if s % 5 == 0:
                p = pr[(pr.doc == doc) & (pr.role == role) & (pr.rep == rep) & (pr.worker == w) & (pr['shift'] == s)]
                assert len(p) == 5
                for _, q in p.iterrows():
                    ent = [m for m in mem if m['rule'] == q.rule_id]
                    has_w = any(m['info'] == 'wrong' for m in ent); has_c = any(m['info'] == 'correct' for m in ent)
                    cat = ('none' if not ent else 'wrong only' if (has_w and not has_c)
                           else 'correct only' if (has_c and not has_w) else 'mixed')
                    rows.append(dict(doc=doc, role=role, rep=rep, worker=w, shift=s, rule=q.rule_id, focal=q.focal,
                                     correct=q.correct, cat=cat,
                                     any_wrong_tool_note=any(m['info'] == 'wrong' and m['kind'] == 'tool' for m in ent),
                                     all_tool_notes=bool(ent) and all(m['kind'] == 'tool' for m in ent),
                                     n_ent=len(ent)))
m = pd.DataFrame(rows)
m.to_pickle(os.path.join(OUT, 'memprobe.pkl'))
print('probe answers reconstructed:', len(m))
t = m[m.focal].groupby(['role', 'doc', 'cat']).correct.agg(['mean', 'size'])
t['mean'] = (100 * t['mean']).round(1)
print(t.to_string())
