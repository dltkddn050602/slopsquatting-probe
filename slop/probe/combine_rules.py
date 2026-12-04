"""Probe flags x slopguard metadata rules on registered, non-popular suggestions.

Positive set: post-release registrations (heldout == post_release). Negative sets: non-popular packages first released
before the suggesting model (established + suspicious_pre) and popular packages. Probe flags use train_probe.py's
threshold (5% FPR on split-B out-of-fold real names): OOF split-B scores for labeled rows, final-model scores for
held-out rows (this reproduces summary-13-models.json). Rules = slopguard verdicts on the 2026-11-30 registry snapshot
with OSV records removed (metadata rules only; OSV is a separate layer).

  python -I slop/probe/combine_rules.py          # from the repo root; writes runs/slop/probe/combo_rules_summary.json
"""
import sys, os, json, glob, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, 'slop', 'guard')]
import numpy as np, pandas as pd
import slopguard as sg, eval_guard as eg

R = os.path.join(ROOT, 'runs', 'slop')


def probe_flags():
    occ = pd.read_csv(f'{R}/probe/occ_LOCAL_ONLY.csv', low_memory=False)
    parts = []
    for f in sorted(glob.glob(f'{R}/probe/out/scores_*_LOCAL_ONLY.npz')):
        m = os.path.basename(f)[len('scores_'):-len('_LOCAL_ONLY.npz')]
        z = np.load(f)
        thr = json.load(open(f'{R}/probe/out/train_{m}.json'))['thr_5fpr_from_B_oof']
        d = pd.DataFrame({'oid': z['oid'], 'm': m})
        for det in ('P1', 'P12'):
            d[f'B_{det}'], d[f'F_{det}'], d[f'thr_{det}'] = z[f'B_{det}'], z[f'final_{det}'], thr[det]
        parts.append(d)
    S = pd.concat(parts).merge(occ, on='oid', how='left')
    S['cat'] = np.select([S.heldout.eq('post_release'), S.heldout.eq('suspicious_pre'),
                          S.label.eq(0) & S.status.eq('popular'), S.label.eq(0), S.label.eq(1)],
                         ['post_release', 'suspicious_pre', 'popular', 'established', 'madeup'], 'other')
    labeled = S.label.isin([0, 1])
    for det in ('P1', 'P12'):
        S[f'flag_{det}'] = np.where(labeled, S[f'B_{det}'], S[f'F_{det}']) >= S[f'thr_{det}']
    return S


def rule_flags(S):
    a = argparse.Namespace(registry=f'{R}/main/cache/registry_pilot_schema_LOCAL_ONLY.jsonl',
                           names=f'{R}/main/names_LOCAL_ONLY.csv', scores=f'{R}/main/scores.csv', tasks=None)
    names, reg, sc, _ = eg.load_inputs(a)
    keys = [k for k in set(zip(S.eco, S.name)) if k in reg]
    facts = {(k[0], sg.norm(*k)): eg.row_to_facts(reg[k], sc.get(k), mal_records=[]) for k in keys}
    popular = sg.Popular.load()
    out = {}
    for tag, cfg in {'r2': {}, 'r1': {'min_rules': 1}}.items():
        res = eg.judge_all(keys, facts, popular, now='2026-11-30', **cfg)
        v = {k: r['verdict'] in ('WARN', 'BLOCK') for k, r in res.items()}
        out[tag] = [v.get(k, False) for k in zip(S.eco, S.name)]
    return out


def main():
    S = probe_flags()
    S = S[S.cat.isin(['post_release', 'established', 'suspicious_pre', 'popular'])].copy()
    for k, v in rule_flags(S).items():
        S[k] = v
    S['lp'], S['probe'] = S.flag_P1, S.flag_P12
    S['lp_or_r2'] = S.lp | S.r2
    S['probe_or_r2'] = S.probe | S.r2
    S['probe_and_r2'] = S.probe & S.r2
    S['probe_and_r1'] = S.probe & S.r1
    cols = ['lp', 'probe', 'r2', 'r1', 'lp_or_r2', 'probe_or_r2', 'probe_and_r2', 'probe_and_r1']
    cats = {'post_release': ['post_release'], 'established': ['established'], 'suspicious_pre': ['suspicious_pre'],
            'nonpop_pre': ['established', 'suspicious_pre'], 'popular': ['popular']}
    out = {}
    for c, cs in cats.items():
        g = S[S.cat.isin(cs)]
        out[c] = {'n': len(g), 'names': int(g[['eco', 'name']].drop_duplicates().shape[0]),
                  'pct': {k: round(100 * g[k].mean(), 1) for k in cols}, 'count': {k: int(g[k].sum()) for k in cols}}
    g = S[S.cat == 'post_release'].groupby(['eco', 'name'])[cols].max()
    out['post_release_names_any_flag'] = {'n': len(g), 'pct': {k: round(100 * g[k].mean(), 1) for k in cols}}
    pm = S[S.cat != 'popular'].assign(pos=lambda d: d.cat.eq('post_release')).groupby(['m', 'pos'])[cols].mean()
    out['per_model'] = {m: {('post' if p else 'nonpop_pre'): {k: round(100 * x[k], 1) for k in cols}
                            for (mm, p), x in pm.iterrows() if mm == m} for m in S.m.unique()}
    json.dump(out, open(f'{R}/probe/combo_rules_summary.json', 'w'), indent=1)
    for c in cats:
        print(c, out[c]['n'], out[c]['pct'])
    print('post_release names', out['post_release_names_any_flag'])


if __name__ == '__main__':
    main()
