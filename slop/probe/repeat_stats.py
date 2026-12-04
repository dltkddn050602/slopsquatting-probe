"""Are names registered after the model's release the ones models repeat most? (aggregates only)
usage: python repeat_stats.py OCC_CSV OUT_JSON"""
import csv, json, sys
from collections import defaultdict
import numpy as np
occ, out = sys.argv[1:3]
rows = list(csv.DictReader(open(occ, encoding='utf-8')))
n_s = defaultdict(int)
seen, by_task = defaultdict(set), defaultdict(set)
for r in rows:
    m = r['aid'].split('|')[0]; k = r['eco'] + ':' + r['name']
    n_s[m] = max(n_s[m], int(r['sample']) + 1)
    seen[(m, r['pid'], k)].add(int(r['sample']))
    by_task[(r['tid'], k)].add(m)
n_models = len(n_s)
cat = lambda r: (r['heldout'] if r['heldout'] in ('post_release', 'suspicious_pre') else
                 'madeup' if r['label'] == '1' else 'popular' if r['label'] == '0' and r['status'] == 'popular' else
                 'established' if r['label'] == '0' else 'other')
acc = defaultdict(lambda: defaultdict(list))
for r in rows:
    m = r['aid'].split('|')[0]; k = r['eco'] + ':' + r['name']; c = cat(r)
    acc[c]['same_prompt_repeat'].append((len(seen[(m, r['pid'], k)]) - 1) / (n_s[m] - 1))
    acc[c]['other_models_same_task'].append((len(by_task[(r['tid'], k)]) - 1) / (n_models - 1))
res = {c: {'n': len(v['same_prompt_repeat']), **{f: round(float(np.mean(x)), 3) for f, x in v.items()}} for c, v in acc.items()}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
