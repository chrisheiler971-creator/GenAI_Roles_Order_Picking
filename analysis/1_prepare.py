import glob, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'analysis')
os.makedirs(OUT, exist_ok=True)

ex, pr, sh = [], [], []
for folder, doc in [('runs', 'gap'), ('runs_full', 'complete')]:
    for f in sorted(glob.glob(os.path.join(ROOT, 'data', folder, '*.events.jsonl'))):
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                d = json.loads(line)
                d['doc'] = doc
                if d['type'] == 'exception':
                    ex.append(d)
                elif d['type'] == 'probe':
                    for j, (a, g, r, v) in enumerate(zip(d['answers'], d['golds'], d['rule_ids'], d['vids'])):
                        pr.append(dict(doc=doc, rep=d['rep'], role=d['role'], worker=d['worker'], shift=d['shift'],
                                       item=j, vid=v, rule_id=r, answer=a, gold=g))
                elif d['type'] == 'shift':
                    sh.append(d)
ex = pd.DataFrame(ex); pr = pd.DataFrame(pr); sh = pd.DataFrame(sh)
with open(os.path.join(ROOT, 'data', 'pools.json'), encoding='utf-8') as fh:
    pool = json.load(fh)['pool']
tacit = sorted(ex.loc[(ex.doc == 'gap') & ex.tacit.astype(bool), 'rule_id'].unique())
ex['focal'] = ex.rule_id.isin(tacit)
pr['focal'] = pr.rule_id.isin(tacit)
pr['generic'] = [pool[v].get('generic') for v in pr.vid]
pr['family'] = [pool[v].get('family') for v in pr.vid]
pr['correct'] = (pr.answer == pr.gold)
ex['error'] = ~ex.correct.astype(bool)
ex.to_pickle(os.path.join(OUT, 'ex.pkl'))
pr.to_pickle(os.path.join(OUT, 'pr.pkl'))
sh.to_pickle(os.path.join(OUT, 'sh.pkl'))
print('focal rules:', tacit)
print('exceptions:', len(ex), '| probe answers:', len(pr), '| shifts:', len(sh))
print('runs per documentation state:', ex.groupby('doc').apply(lambda d: d.groupby(['role', 'rep']).ngroups).to_dict())
print('missing probe answers:', int(pr.answer.isna().sum()), '| fallbacks:', int(ex.fallback.sum()),
      '| refusals:', int(ex.refusal.sum()))
