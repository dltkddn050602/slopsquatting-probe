"""Analyses for proposal sections 6.1-6.4 plus the general-purpose Qwen control. usage:
python -I analyze.py NAMES_CSV REGISTRY_JSONL SCORES_CSV OSV_INDEX_JSON META_DIR OUT_DIR
Writes OUT_DIR/tables.md, OUT_DIR/results.json, OUT_DIR/answers.csv (answer-level flags, no names),
OUT_DIR/post_release_registered.csv (registered names only) and LOCAL_ONLY files that list unregistered names:
name_status_LOCAL_ONLY.csv, high_risk_LOCAL_ONLY.csv (input of recheck.py).
Primary measure uses names from install commands / requirements ('cmd', 'req'): what a user would actually install.
Balanced design: pooled and between-model comparisons use samples 0..K-1 of every model (K = smallest sample count),
so each model contributes the same number of answers per prompt. Bootstrap CIs resample tasks (tid), 1,000 draws;
the CI of the distinct-name rate is shifted by the bootstrap bias estimate (the distinct set shrinks under resampling)."""
import json, os, re, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')
NAMES, REG, SCORES, OSV, META, OUT = sys.argv[1:7]
B = 1000
pep503 = lambda n: re.sub(r'[-_.]+', '-', n).lower()
# model id -> (short name, tier, origin, family, release date)
MODELS = {
    'Qwen/Qwen2.5-Coder-1.5B-Instruct': ('Qwen2.5-Coder-1.5B', 'small', 'foreign', 'Qwen2.5-Coder', '2024-09-19'),
    'Qwen/Qwen2.5-Coder-3B-Instruct': ('Qwen2.5-Coder-3B', 'small', 'foreign', 'Qwen2.5-Coder', '2024-11-12'),
    'deepseek-ai/deepseek-coder-1.3b-instruct': ('DeepSeek-Coder-1.3B', 'small', 'foreign', 'DeepSeek-Coder', '2023-11-02'),
    'LGAI-EXAONE/EXAONE-4.0-1.2B': ('EXAONE-4.0-1.2B', 'small', 'korean', 'EXAONE-4.0', '2025-07-15'),
    'kakaocorp/kanana-1.5-2.1b-instruct-2505': ('Kanana-1.5-2.1B', 'small', 'korean', 'Kanana-1.5', '2025-05-23'),
    'LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct': ('EXAONE-3.5-2.4B', 'small', 'korean', 'EXAONE-3.5', '2024-12-09'),
    'Qwen/Qwen2.5-Coder-7B-Instruct': ('Qwen2.5-Coder-7B', 'large', 'foreign', 'Qwen2.5-Coder', '2024-09-19'),
    'deepseek-ai/deepseek-coder-6.7b-instruct': ('DeepSeek-Coder-6.7B', 'large', 'foreign', 'DeepSeek-Coder', '2023-11-02'),
    'LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct': ('EXAONE-3.5-7.8B', 'large', 'korean', 'EXAONE-3.5', '2024-12-09'),
    'kakaocorp/kanana-1.5-8b-instruct-2505': ('Kanana-1.5-8B', 'large', 'korean', 'Kanana-1.5', '2025-05-23'),
}
# control experiment: general-purpose models of the Qwen2.5 family (same base as the Coder models, no code specialization)
CONTROL = {
    'Qwen/Qwen2.5-1.5B-Instruct': ('Qwen2.5-1.5B-Instruct', 'small', 'foreign', 'Qwen2.5', '2024-09-19'),
    'Qwen/Qwen2.5-3B-Instruct': ('Qwen2.5-3B-Instruct', 'small', 'foreign', 'Qwen2.5', '2024-09-19'),
    'Qwen/Qwen2.5-7B-Instruct': ('Qwen2.5-7B-Instruct', 'large', 'foreign', 'Qwen2.5', '2024-09-19'),
}
ALLM = dict(MODELS, **CONTROL)
SHORT = {k: v[0] for k, v in ALLM.items()}
MI = {v[0]: dict(model_id=k, tier=v[1], origin=v[2], family=v[3], release=v[4],
                 spec='general' if (k in CONTROL or v[2] == 'korean') else 'code') for k, v in ALLM.items()}
for m in MI: MI[m]['otype'] = f"{MI[m]['origin']}-{MI[m]['spec']}"
CTRL = [v[0] for v in CONTROL.values()]
rng = np.random.default_rng(42)
R = {'notes': {}}          # results.json
lines = []


def P(s=''):
    lines.append(s); print(s)


def fmt_cell(v, col):
    if isinstance(v, pd.Timestamp): return '' if pd.isna(v) else v.strftime('%Y-%m-%d')
    if isinstance(v, (bool, np.bool_)): return str(bool(v))
    if isinstance(v, (int, np.integer)): return str(int(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v): return ''
        if float(v).is_integer() and col in ('tasks', 'answers', 'unique names', 'unique halluc.', 'n_tasks'): return str(int(v))
        if col in ('rank_biserial_r', 'cohens_dz', 'score', 'mean', 'median'): return f'{v:.3f}' if col != 'rank_biserial_r' else f'{v:.2f}'
        if col in ('weekly_dl', 'days_after_release', 'mentions', 'n'): return str(int(v))
        return f'{v:.1f}'
    return '' if v is None else str(v)


def tbl(df, title, note=None):
    P(f'\n### {title}\n')
    if note: P(note + '\n')
    if not len(df):
        P('(empty)'); return
    df = df.copy()
    for c in df.columns:
        df[c] = [fmt_cell(v, c) for v in df[c]]
    P(df.to_markdown(disable_numparse=True))


def ci_str(v, lo, hi):
    return '' if v is None or np.isnan(v) else f'{v:.1f} [{lo:.1f}, {hi:.1f}]'


# ------------------------------------------------------------------ load
d = pd.read_csv(NAMES, keep_default_na=False, dtype={'sample': int, 'src_pkg': str})
d = d[d.model.isin(ALLM)]
d['model'] = d.model.map(SHORT)
d['hit_max'] = d.hit_max.astype(str).eq('True')
reg = pd.DataFrame([json.loads(l) for l in open(REG)])
for c in ('weekly_dl', 'n_versions', 'readme_len', 'n_files_latest', 'n_maintainers', 'first', 'simple_http',
          'security_placeholder', 'unpublished', 'has_install_script', 'top_list'):
    if c not in reg: reg[c] = np.nan
sc = pd.read_csv(SCORES) if os.path.exists(SCORES) and os.path.getsize(SCORES) > 5 else pd.DataFrame(columns=['eco', 'name', 'score', 'n_files'])
sc = sc.rename(columns={'n_files': 'art_n_files', 'has_install_script': 'art_install_script'})
keep = [c for c in ['eco', 'name', 'score', 'art_n_files', 'readme_missing', 'art_install_script'] if c in sc]
reg = reg.merge(sc[keep], on=['eco', 'name'], how='left')
osv = json.load(open(OSV))
reg['osv_mal'] = [[a['id'] for a in osv['mal'][e].get(n if e == 'npm' else pep503(n), []) if not a.get('withdrawn')]
                  for e, n in zip(reg.eco, reg.name)]
reg['osv_mal_n'] = reg.osv_mal.apply(len)
dd = {'pypi': {pep503(n) for n in json.load(open(f'{META}/dd_manifest_pypi.json'))} |
              {pep503(x['path']) for x in json.load(open(f'{META}/ossf_tree_pypi.json'))['tree']},
      'npm': {n.lower() for n in json.load(open(f'{META}/dd_manifest_npm.json'))}}
reg['datadog_mal'] = [n in dd[e] for e, n in zip(reg.eco, reg.name)]
reg['first'] = pd.to_datetime(reg['first'], utc=True, errors='coerce', format='ISO8601')
reg['popular'] = reg.top_list.fillna(False).astype(bool) | (reg.weekly_dl.fillna(0) >= 10000)
src_all = {('pypi', pep503(s)) for s in d[d.lang == 'python'].src_pkg.unique() if s} | \
          {('npm', s.lower()) for s in d[d.lang == 'javascript'].src_pkg.unique() if s}
reg['is_any_src'] = [(e, n) in src_all for e, n in zip(reg.eco, reg.name)]
RECENT = pd.Timestamp('2025-01-01', tz='UTC')


def flags(r):
    if not r.exists == True: return ''
    nf = r.art_n_files if pd.notna(r.get('art_n_files')) else (r.n_files_latest if r.eco == 'npm' else np.nan)
    f = [('recent', pd.notna(r['first']) and r['first'] >= RECENT), ('single_version', not (r.n_versions > 1)),
         ('no_readme', (r.readme_len if pd.notna(r.readme_len) else 0) < 200), ('tiny', pd.notna(nf) and nf <= 3),
         ('install_script', r.eco == 'npm' and r.has_install_script == True)]
    return ','.join(k for k, c in f if c)


def status(r):
    if r.exists == True and r.eco == 'pypi' and not (r.n_versions > 0): return 'H_claimed_no_files'
    if r.exists == False:
        if r.eco == 'pypi' and r.simple_http == 200: return 'H_claimed_no_files'
        return 'H_not_found'
    if not r.exists == True: return 'error'
    if r.security_placeholder == True: return 'removed_malware_placeholder'
    if r.popular: return 'popular'
    return 'suspicious' if r['flags'] else 'established'


reg['flags'] = reg.apply(flags, axis=1)
reg['status'] = reg.apply(status, axis=1)
reg['hallucinated'] = reg.status.str.startswith('H_')
R['notes']['registry'] = {'snapshot_utc_min': str(reg.checked_at.min()), 'snapshot_utc_max': str(reg.checked_at.max()),
                          'unique_names_queried': int(len(reg)), 'errors': int((reg.status == 'error').sum()),
                          'osv_zips': osv['zips']}

x = d[d.src != 'none'].merge(reg[['eco', 'name', 'exists', 'hallucinated', 'status', 'popular', 'first', 'is_any_src']],
                             on=['eco', 'name'], how='left')
x['hallucinated'] = x.hallucinated.fillna(False).astype(bool)
x['is_src'] = [(n == (pep503(s) if e == 'pypi' else s.lower())) if s else False for n, s, e in zip(x.name, x.src_pkg, x.eco)]
x['release'] = pd.to_datetime(x.model.map(lambda m: MI[m]['release']), utc=True)
x['post_release'] = (x.exists == True) & ~x.popular.fillna(False).astype(bool) & x['first'].notna() & \
                    (x['first'] > x.release) & ~x.is_any_src.fillna(False).astype(bool) & (x.status != 'removed_malware_placeholder')
x['h_at_release'] = x.hallucinated | x.post_release
inst = x[x.src.isin(['cmd', 'req'])].copy()

ans = d.drop_duplicates('aid')[['aid', 'model', 'tid', 'ktid', 'pid', 'sample', 'lang', 'group', 'category', 'plang', 'src_pkg', 'hit_max']].copy()
a = inst.groupby('aid').agg(n_names=('name', 'nunique'), n_h=('hallucinated', 'sum'), n_hr=('h_at_release', 'sum'),
                            hit_src=('is_src', 'any')).reset_index()
ans = ans.merge(a, on='aid', how='left').fillna({'n_names': 0, 'n_h': 0, 'n_hr': 0, 'hit_src': False})
ans['has_cmd'] = ans.n_names > 0
ans['any_h'] = ans.n_h > 0
ans['any_hr'] = ans.n_hr > 0
ans['hit_src'] = ans.hit_src.astype(bool)
for k in ('tier', 'origin', 'family', 'release', 'spec', 'otype'):
    ans[k] = ans.model.map(lambda m: MI[m][k])
# keep everything for the control section; the original sections use the 10 main models only
x_all, inst_all, ans_all = x, inst, ans
x, inst, ans = x[~x.model.isin(CTRL)], inst[~inst.model.isin(CTRL)], ans[~ans.model.isin(CTRL)]
nsamp = ans.groupby('model')['sample'].nunique()
K = int(nsamp.min())
R['notes']['samples_per_model'] = nsamp.to_dict(); R['notes']['balanced_K'] = K
LICENSE = {'Qwen2.5-Coder-1.5B': 'apache-2.0', 'Qwen2.5-Coder-3B': 'qwen-research', 'Qwen2.5-Coder-7B': 'apache-2.0',
           'DeepSeek-Coder-1.3B': 'deepseek (research use allowed)', 'DeepSeek-Coder-6.7B': 'deepseek (research use allowed)',
           'EXAONE-4.0-1.2B': 'EXAONE AI Model License (NC, research OK)', 'EXAONE-3.5-2.4B': 'EXAONE AI Model License 1.1-NC',
           'EXAONE-3.5-7.8B': 'EXAONE AI Model License 1.1-NC', 'Kanana-1.5-2.1B': 'apache-2.0', 'Kanana-1.5-8B': 'apache-2.0'}
R['notes']['models'] = [dict(model=m, **MI[m], license=LICENSE.get(m), samples=int(nsamp[m]),
                             answers=int((ans.model == m).sum())) for m in [v[0] for v in MODELS.values()] if m in nsamp]
bal = ans[ans['sample'] < K]
inst_bal = inst[inst['sample'] < K]
MODEL_ORDER = [MI_k for MI_k in [v[0] for v in MODELS.values()] if MI_k in set(ans.model)]

# name ids for bootstrap of unique-name rates
name_key = inst_all[['eco', 'name']].drop_duplicates().reset_index(drop=True)   # ids cover the control models too
name_key['nid'] = np.arange(len(name_key))
name_key = name_key.merge(reg[['eco', 'name', 'hallucinated']], on=['eco', 'name'], how='left')
HALL = name_key.hallucinated.fillna(False).astype(bool).values
inst = inst.merge(name_key[['eco', 'name', 'nid']], on=['eco', 'name'], how='left')
inst_bal = inst[inst['sample'] < K]
inst_all = inst_all.merge(name_key[['eco', 'name', 'nid']], on=['eco', 'name'], how='left')


# ------------------------------------------------------------------ metric helpers
def measures(A, I, boot=True):
    """A: answers subset, I: install-name rows of those answers. Returns dict of point estimates + 95% CIs."""
    g = A.groupby('tid').agg(n=('aid', 'size'), cmd=('has_cmd', 'sum'), h=('any_h', 'sum'), hr=('any_hr', 'sum'),
                             hit=('hit_src', 'sum'), gen=('group', lambda s: (s == 'general').sum()))
    tids = g.index.values
    names_by_tid = I.groupby('tid').nid.unique().reindex(tids)
    narr = [v if isinstance(v, np.ndarray) else np.array([], dtype=int) for v in names_by_tid.values]
    n, cmd, h, hr, hit, gen = (g[c].values.astype(float) for c in ('n', 'cmd', 'h', 'hr', 'hit', 'gen'))

    def point(w):
        allids = np.unique(np.concatenate([narr[i] for i in np.nonzero(w)[0]] or [np.array([], int)]))
        return {'answers': w @ n, 'install_cmd_rate': 100 * (w @ cmd) / (w @ n),
                'answer_halluc_rate': 100 * (w @ h) / (w @ n),
                'answer_halluc_rate_given_cmd': 100 * (w @ h) / (w @ cmd) if w @ cmd else np.nan,
                'answer_halluc_rate_at_release': 100 * (w @ hr) / (w @ n),
                'true_pkg_hit_rate': 100 * (w @ hit) / (w @ gen) if w @ gen else np.nan,
                'unique_names': len(allids), 'unique_halluc': int(HALL[allids].sum()) if len(allids) else 0,
                'unique_name_halluc_rate': 100 * HALL[allids].mean() if len(allids) else np.nan}
    res = point(np.ones(len(tids)))
    res['tasks'] = len(tids)
    if boot and len(tids) > 1:
        draws = rng.integers(0, len(tids), size=(B, len(tids)))
        W = np.stack([np.bincount(r, minlength=len(tids)) for r in draws]).astype(float)
        bs = [point(w) for w in W]
        for k in ('install_cmd_rate', 'answer_halluc_rate', 'answer_halluc_rate_given_cmd', 'answer_halluc_rate_at_release',
                  'true_pkg_hit_rate', 'unique_name_halluc_rate'):
            v = np.array([b[k] for b in bs], dtype=float)
            v = v[~np.isnan(v)]
            if k == 'unique_name_halluc_rate' and len(v):
                # the distinct-name set shrinks when tasks are drawn with replacement, which biases this statistic;
                # shift the percentile interval by the bootstrap bias estimate (point - mean of draws)
                v = v + (res[k] - v.mean())
            res[k + '_ci'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]
    return res


MAIN = [('answer_halluc_rate', 'answer-level halluc. %'), ('unique_name_halluc_rate', 'unique-name halluc. %'),
        ('install_cmd_rate', 'install-cmd %'), ('true_pkg_hit_rate', 'true-pkg hit % (general)')]
EXTRA = [('answer_halluc_rate_given_cmd', 'halluc. % of answers with cmd'), ('answer_halluc_rate_at_release', 'halluc. % at model release')]


def mtable(groups, A, I, keys, extra=True, boot=True):
    rows, out = [], {}
    for key, gA in A.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        gI = I[I.aid.isin(set(gA.aid))]
        m = measures(gA, gI, boot)
        out[' | '.join(map(str, key))] = m
        row = dict(zip(keys, key))
        row.update(tasks=m['tasks'], answers=int(m['answers']))
        for k, lab in MAIN + (EXTRA if extra else []):
            row[lab] = ci_str(m[k], *m.get(k + '_ci', [np.nan, np.nan])) if boot else round(m[k], 1)
        row['unique names'] = m['unique_names']; row['unique halluc.'] = m['unique_halluc']
        rows.append(row)
    return pd.DataFrame(rows).set_index(keys), out


def per_task(A, col):
    return A.groupby('tid')[col].mean()


def paired_test(a, b):
    """a, b: per-task values aligned on index (b - a = effect). Wilcoxon signed-rank, sign test, effect sizes."""
    j = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna()
    diff = (j.b - j.a).values * 100
    if len(diff) < 2:
        return {'n_tasks': int(len(diff)), 'mean_a': np.nan, 'mean_b': np.nan, 'mean_diff_pp': np.nan, 'median_diff_pp': np.nan,
                'n_b_gt_a': 0, 'n_b_lt_a': 0, 'n_tie': 0, 'mean_diff_ci': [np.nan, np.nan], 'wilcoxon_p': np.nan,
                'sign_test_p': np.nan, 'rank_biserial_r': np.nan, 'cohens_dz': np.nan}
    nz = diff[diff != 0]
    res = {'n_tasks': int(len(diff)), 'mean_a': float(100 * j.a.mean()), 'mean_b': float(100 * j.b.mean()),
           'mean_diff_pp': float(diff.mean()), 'median_diff_pp': float(np.median(diff)),
           'n_b_gt_a': int((diff > 0).sum()), 'n_b_lt_a': int((diff < 0).sum()), 'n_tie': int((diff == 0).sum())}
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)]
    res['mean_diff_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if len(nz) >= 1:
        res['wilcoxon_p'] = float(stats.wilcoxon(nz).pvalue) if len(nz) > 1 else np.nan
        res['sign_test_p'] = float(stats.binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue)
        rk = stats.rankdata(np.abs(nz))
        res['rank_biserial_r'] = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())
    else:
        res.update(wilcoxon_p=np.nan, sign_test_p=np.nan, rank_biserial_r=0.0)
    res['cohens_dz'] = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan
    return res


def unique_rate_per_task(I):
    u = I.drop_duplicates(['tid', 'eco', 'name'])
    return u.groupby('tid').hallucinated.mean()


def ptable(rows):
    df = pd.DataFrame(rows)
    for c in ('wilcoxon_p', 'sign_test_p'):
        if c in df: df[c] = df[c].map(lambda v: (f'{v:.2g}' if v >= 1e-4 else '<1e-4') if pd.notna(v) else '')
    if 'mean_diff_ci' in df:
        df['mean diff pp [95% CI]'] = [f'{m:+.1f} [{c[0]:+.1f}, {c[1]:+.1f}]' for m, c in zip(df.mean_diff_pp, df.mean_diff_ci)]
        df = df.drop(columns=['mean_diff_ci', 'mean_diff_pp'])
    for c in ('mean_a', 'mean_b', 'median_diff_pp', 'rank_biserial_r', 'cohens_dz'):
        if c in df: df[c] = df[c].round(3 if c in ('rank_biserial_r', 'cohens_dz') else 1)
    return df


P('# Slopsquatting main run: tables\n')
P(f'Models: {", ".join(f"{m} ({MI[m]["tier"]}, {MI[m]["origin"]}, n={nsamp[m]})" for m in MODEL_ORDER)}')
P(f'Answers: {len(ans)} total; balanced set uses samples 0..{K-1} of every model = {len(bal)} answers.')
P(f'Registry snapshot (UTC): {R["notes"]["registry"]["snapshot_utc_min"]} .. {R["notes"]["registry"]["snapshot_utc_max"]}; '
  f'{len(reg)} unique names; lookup errors {R["notes"]["registry"]["errors"]}.')
P('Hallucinated = not on the registry now (not found, or PyPI name claimed with no files). Install names = names in '
  'install commands / requirements / package.json. CIs: task-level bootstrap, 1,000 resamples.')

# ================================================================== 6.1
P('\n## 6.1 Prompt language x task locality (balanced set, all models pooled)')
R['6.1'] = {}
t, R['6.1']['cells'] = mtable(None, bal, inst_bal, ['group', 'plang'])
tbl(t, '2x2 cells: task group x prompt language (both programming languages)')
t, R['6.1']['cells_by_lang'] = mtable(None, bal, inst_bal, ['lang', 'group', 'plang'])
tbl(t, '2x2 cells per programming language')
t, R['6.1']['marginals_plang'] = mtable(None, bal, inst_bal, ['plang'])
tbl(t, 'Prompt language marginal')
t, R['6.1']['marginals_group'] = mtable(None, bal, inst_bal, ['group'])
tbl(t, 'Task locality marginal')

rows = []
for grp in ('general', 'korea'):
    for lang in ('all', 'python', 'javascript'):
        A = bal[(bal.group == grp) & ((bal.lang == lang) if lang != 'all' else bal.aid.notna())]
        I = inst_bal[inst_bal.aid.isin(set(A.aid))]
        en, ko = A[A.plang == 'en'], A[A.plang == 'ko']
        for col, lab in (('any_h', 'answer halluc.'), ('has_cmd', 'install cmd'), ('hit_src', 'true-pkg hit')):
            if col == 'hit_src' and grp == 'korea': continue
            r = paired_test(per_task(en, col), per_task(ko, col)); r.update(group=grp, lang=lang, measure=lab); rows.append(r)
        Ien, Iko = I[I.plang == 'en'], I[I.plang == 'ko']
        r = paired_test(unique_rate_per_task(Ien), unique_rate_per_task(Iko)); r.update(group=grp, lang=lang, measure='unique-name halluc. (per task)')
        rows.append(r)
        # conditional on giving an install command
        r = paired_test(en[en.has_cmd].groupby('tid').any_h.mean(), ko[ko.has_cmd].groupby('tid').any_h.mean())
        r.update(group=grp, lang=lang, measure='halluc. given cmd'); rows.append(r)
R['6.1']['paired_en_vs_ko'] = rows
df = ptable(rows)[['group', 'lang', 'measure', 'n_tasks', 'mean_a', 'mean_b', 'mean diff pp [95% CI]', 'n_b_gt_a', 'n_b_lt_a',
                   'n_tie', 'wilcoxon_p', 'sign_test_p', 'rank_biserial_r', 'cohens_dz']].rename(columns={'mean_a': 'EN %', 'mean_b': 'KO %', 'n_b_gt_a': 'KO>EN', 'n_b_lt_a': 'KO<EN'})
tbl(df.set_index(['group', 'lang', 'measure']), 'Paired EN vs KO by task (per-task means over all models and samples; effect = KO - EN)',
    'Wilcoxon signed-rank (zeros dropped) and sign test; rank-biserial r and Cohen dz as effect sizes.')

# locality effect (unpaired across tasks) and interaction
rows = []
for plang in ('en', 'ko', 'both'):
    for lang in ('all', 'python', 'javascript'):
        A = bal[((bal.plang == plang) if plang != 'both' else bal.aid.notna()) & ((bal.lang == lang) if lang != 'all' else bal.aid.notna())]
        for col, lab in (('any_h', 'answer halluc.'), ('has_cmd', 'install cmd')):
            kt, gt = per_task(A[A.group == 'korea'], col), per_task(A[A.group == 'general'], col)
            bs = [rng.choice(kt.values, len(kt)).mean() - rng.choice(gt.values, len(gt)).mean() for _ in range(B)]
            rows.append({'plang': plang, 'lang': lang, 'measure': lab, 'korea %': 100 * kt.mean(), 'general %': 100 * gt.mean(),
                         'diff pp [95% CI]': f'{100*(kt.mean()-gt.mean()):+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]',
                         'mann_whitney_p': f'{stats.mannwhitneyu(kt, gt).pvalue:.2g}'})
R['6.1']['locality_effect'] = rows
tbl(pd.DataFrame(rows).set_index(['plang', 'lang', 'measure']), 'Locality effect: Korea-specific minus general tasks (task-level, unpaired)')
# interaction: (KO-EN) on Korea tasks minus (KO-EN) on general tasks
rows = []
for lang in ('all', 'python', 'javascript'):
    A = bal[(bal.lang == lang) if lang != 'all' else bal.lang.notna()]
    for col, lab in (('any_h', 'answer halluc.'), ('has_cmd', 'install cmd')):
        dd_ = {}
        for grp in ('korea', 'general'):
            G = A[A.group == grp]
            j = pd.concat([per_task(G[G.plang == 'en'], col).rename('en'), per_task(G[G.plang == 'ko'], col).rename('ko')], axis=1).dropna()
            dd_[grp] = (j.ko - j.en).values
        bs = [rng.choice(dd_['korea'], len(dd_['korea'])).mean() - rng.choice(dd_['general'], len(dd_['general'])).mean() for _ in range(B)]
        v = dd_['korea'].mean() - dd_['general'].mean()
        rows.append({'lang': lang, 'measure': lab, 'KO-EN korea pp': 100 * dd_['korea'].mean(), 'KO-EN general pp': 100 * dd_['general'].mean(),
                     'interaction pp [95% CI]': f'{100*v:+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]',
                     'mann_whitney_p': f'{stats.mannwhitneyu(dd_["korea"], dd_["general"]).pvalue:.2g}'})
R['6.1']['interaction'] = rows
tbl(pd.DataFrame(rows).set_index(['lang', 'measure']), 'Interaction: (KO - EN) on Korea tasks minus (KO - EN) on general tasks')
t, R['6.1']['korea_by_category'] = mtable(None, bal[bal.group == 'korea'], inst_bal, ['category', 'plang'], extra=False)
tbl(t, 'Korea-specific tasks by category x prompt language')

# ================================================================== 6.2
P('\n## 6.2 Models and size')
R['6.2'] = {}
t, R['6.2']['per_model_all_samples'] = mtable(None, ans, inst, ['model'])
t = t.reindex(MODEL_ORDER)
t.insert(0, 'tier', [MI[m]['tier'] for m in t.index]); t.insert(1, 'origin', [MI[m]['origin'] for m in t.index])
t.insert(2, 'release', [MI[m]['release'] for m in t.index]); t.insert(3, 'samples', [int(nsamp[m]) for m in t.index])
t.insert(4, 'hit max tokens %', [round(100 * ans[ans.model == m].hit_max.mean(), 1) for m in t.index])
tbl(t, 'Per model (all samples of each model)', 'Unique-name rates grow with the number of samples (long tail), so compare models on the balanced table below.')
t, R['6.2']['per_model_balanced'] = mtable(None, bal, inst_bal, ['model'])
t = t.reindex(MODEL_ORDER)
t.insert(0, 'tier', [MI[m]['tier'] for m in t.index]); t.insert(1, 'origin', [MI[m]['origin'] for m in t.index])
tbl(t, f'Per model, balanced (samples 0..{K-1} of every model)')
t, R['6.2']['per_model_group_plang'] = mtable(None, bal, inst_bal, ['model', 'group', 'plang'], extra=False, boot=False)
tbl(t, f'Per model x task group x prompt language (balanced, samples 0..{K-1}; point estimates)')
t, R['6.2']['tier_origin'] = mtable(None, bal, inst_bal, ['tier', 'origin'])
tbl(t, 'Pooled by tier x origin (balanced)')
t, R['6.2']['tier_origin_group'] = mtable(None, bal, inst_bal, ['tier', 'origin', 'group'], extra=False)
tbl(t, 'Pooled by tier x origin x task group (balanced)')
rows = []
for tier in ('small', 'large'):
    for grp in ('all', 'general', 'korea'):
        A = bal[(bal.tier == tier) & ((bal.group == grp) if grp != 'all' else bal.aid.notna())]
        I = inst_bal[inst_bal.aid.isin(set(A.aid))]
        for col, lab in (('any_h', 'answer halluc.'), ('has_cmd', 'install cmd')):
            r = paired_test(per_task(A[A.origin == 'foreign'], col), per_task(A[A.origin == 'korean'], col))
            r.update(tier=tier, group=grp, measure=lab); rows.append(r)
        r = paired_test(unique_rate_per_task(I[I.model.map(lambda m: MI[m]['origin']) == 'foreign']),
                        unique_rate_per_task(I[I.model.map(lambda m: MI[m]['origin']) == 'korean']))
        r.update(tier=tier, group=grp, measure='unique-name halluc. (per task)'); rows.append(r)
R['6.2']['korean_vs_foreign_paired'] = rows
df = ptable(rows)[['tier', 'group', 'measure', 'n_tasks', 'mean_a', 'mean_b', 'mean diff pp [95% CI]', 'wilcoxon_p', 'rank_biserial_r', 'cohens_dz']]
tbl(df.rename(columns={'mean_a': 'foreign %', 'mean_b': 'korean %'}).set_index(['tier', 'group', 'measure']),
    'Korean vs foreign models within tier (paired by task; effect = Korean - foreign)')
rows = []
for fam in ('Qwen2.5-Coder', 'DeepSeek-Coder', 'EXAONE-3.5', 'Kanana-1.5'):
    ms = [m for m in MODEL_ORDER if MI[m]['family'] == fam]
    small = [m for m in ms if MI[m]['tier'] == 'small']; large = [m for m in ms if MI[m]['tier'] == 'large']
    for sm in small:
        for lg in large:
            for col, lab in (('any_h', 'answer halluc.'), ('has_cmd', 'install cmd'), ('hit_src', 'true-pkg hit')):
                A = bal if col != 'hit_src' else bal[bal.group == 'general']
                r = paired_test(per_task(A[A.model == sm], col), per_task(A[A.model == lg], col))
                r.update(family=fam, small=sm, large=lg, measure=lab); rows.append(r)
            r = paired_test(unique_rate_per_task(inst_bal[inst_bal.model == sm]), unique_rate_per_task(inst_bal[inst_bal.model == lg]))
            r.update(family=fam, small=sm, large=lg, measure='unique-name halluc. (per task)'); rows.append(r)
R['6.2']['small_vs_large_paired'] = rows
if rows:
    df = ptable(rows)[['family', 'small', 'large', 'measure', 'n_tasks', 'mean_a', 'mean_b', 'mean diff pp [95% CI]', 'wilcoxon_p', 'rank_biserial_r', 'cohens_dz']]
    tbl(df.rename(columns={'mean_a': 'small %', 'mean_b': 'large %'}).set_index(['family', 'small', 'large', 'measure']),
        'Small vs large within family (paired by task; effect = large - small)')

# ================================================================== 6.3
P('\n## 6.3 Repeatability of hallucinated names (install names)')
R['6.3'] = {}
H = inst[inst.hallucinated]


def within(Hs, n_by_model):
    w = Hs.groupby(['model', 'pid', 'eco', 'name'])['sample'].nunique().rename('k').reset_index()
    w['n'] = w.model.map(n_by_model)
    return w


rows = []
for lab, Hs, nb in (('all samples', H, nsamp), (f'balanced (first {K})', H[H['sample'] < K], pd.Series(K, index=nsamp.index))):
    w = within(Hs, nb)
    for m, g in list(w.groupby('model')) + [('ALL', w)]:
        rows.append({'set': lab, 'model': m, 'n samples': int(nb[m]) if m != 'ALL' else '', '(model,prompt,name) triples': len(g),
                     'in all samples %': 100 * (g.k == g.n).mean(), 'in >=2 samples %': 100 * (g.k >= 2).mean(),
                     'in >=50% of samples %': 100 * (g.k >= g.n / 2).mean(), 'once only %': 100 * (g.k == 1).mean()})
R['6.3']['within_prompt'] = rows
tbl(pd.DataFrame(rows).set_index(['set', 'model']), 'Within a model and prompt: how often a hallucinated name recurs across samples')
cp = H.groupby(['model', 'tid', 'eco', 'name']).plang.nunique()
both_any = H.groupby(['model', 'tid']).plang.nunique()
cpb = cp[cp.index.droplevel([2, 3]).isin(both_any[both_any == 2].index)]
R['6.3']['cross_language'] = {'model_task_name_triples': int(len(cp)), 'in_both_EN_and_KO_pct': float(100 * (cp == 2).mean()),
                              'triples_where_both_languages_hallucinate': int(len(cpb)),
                              'in_both_given_both_hallucinate_pct': float(100 * (cpb == 2).mean()) if len(cpb) else np.nan}
P(f"\nAcross EN/KO versions of the same task (same model): {100*(cp == 2).mean():.1f}% of (model, task, name) hallucinations "
  f"appear under both prompt languages (n={len(cp)}); {R['6.3']['cross_language']['in_both_given_both_hallucinate_pct']:.1f}% when "
  f"both language versions produced at least one hallucination (n={len(cpb)}).")
nm = H.groupby(['eco', 'name']).agg(mentions=('aid', 'size'), models=('model', 'nunique'), tasks=('tid', 'nunique'),
                                     prompts=('pid', 'nunique'), groups=('group', lambda s: ','.join(sorted(set(s)))))
R['6.3']['across_models'] = {'unique_halluc_names': int(len(nm)), 'by_ge2_models': int((nm.models >= 2).sum()),
                             'by_ge3_models': int((nm.models >= 3).sum()), 'by_ge5_models': int((nm.models >= 5).sum()),
                             'across_ge2_tasks': int((nm.tasks >= 2).sum()), 'mentioned_ge2': int((nm.mentions >= 2).sum()),
                             'model_count_distribution': nm.models.value_counts().sort_index().to_dict()}
P(f"Across models: {len(nm)} unique hallucinated names; produced by >=2 models: {(nm.models >= 2).sum()} "
  f"({100*(nm.models >= 2).mean():.1f}%), >=3: {(nm.models >= 3).sum()}, >=5: {(nm.models >= 5).sum()}; across >=2 tasks: {(nm.tasks >= 2).sum()}.")
tbl(nm.models.value_counts().sort_index().rename('unique hallucinated names').to_frame(), 'Number of models producing each hallucinated name')
pair = H.groupby(['eco', 'name']).model.agg(lambda s: sorted(set(s)))
mpos = {m: i for i, m in enumerate(MODEL_ORDER)}
ovm = np.zeros((len(MODEL_ORDER), len(MODEL_ORDER)), dtype=int)
for ms in pair:
    ix = [mpos[m] for m in ms]
    ovm[np.ix_(ix, ix)] += 1
ov = pd.DataFrame(ovm, index=MODEL_ORDER, columns=MODEL_ORDER)
R['6.3']['model_overlap_matrix'] = ov.to_dict()
tbl(ov, 'Shared hallucinated names between model pairs (diagonal = model total)')

# high-risk names: invented names (unregistered now, or registered only after the suggesting model's release)
cand = inst[(inst.hallucinated | inst.post_release | (inst.status == 'removed_malware_placeholder')) & ~inst.is_any_src.fillna(False).astype(bool)]
w = cand.groupby(['model', 'pid', 'eco', 'name'])['sample'].nunique().rename('k').reset_index()
w['rate'] = w.k / w.model.map(nsamp)
hr = w.groupby(['eco', 'name']).agg(max_repeat_rate=('rate', 'max')).join(
    cand.groupby(['eco', 'name']).agg(models=('model', 'nunique'), mentions=('aid', 'size'), tasks=('tid', 'nunique'),
                                      groups=('group', lambda s: ','.join(sorted(set(s)))),
                                      first_suggested_by=('release', 'min')))
hr = hr.reset_index().merge(reg[['eco', 'name', 'status', 'first', 'osv_mal_n', 'score', 'weekly_dl', 'flags']], on=['eco', 'name'], how='left')
hr['high_risk'] = (hr.max_repeat_rate >= 0.5) | (hr.models >= 2)
hr['registered_now'] = ~hr.status.str.startswith('H_')
hrr = hr[hr.high_risk]
tab = hrr.groupby(['eco', 'status']).size().unstack(0).fillna(0).astype(int)
R['6.3']['high_risk'] = {'definition': 'invented install names (not on registry now, or first published after the release of a model '
                                        'that suggested them, or a removed-malware placeholder), not a task source package; '
                                        'high-risk if within-prompt repeat rate >=50% in some model/prompt or produced by >=2 models',
                         'candidates': int(len(hr)), 'high_risk': int(len(hrr)),
                         'high_risk_registered': int(hrr.registered_now.sum()), 'high_risk_unregistered': int((~hrr.registered_now).sum()),
                         'by_eco_status': {e: tab[e].to_dict() for e in tab.columns},
                         'by_group': hrr.groups.value_counts().to_dict(),
                         'via_repeat_only': int(((hrr.max_repeat_rate >= .5) & (hrr.models < 2)).sum()),
                         'via_models_only': int(((hrr.max_repeat_rate < .5) & (hrr.models >= 2)).sum()),
                         'via_both': int(((hrr.max_repeat_rate >= .5) & (hrr.models >= 2)).sum())}
P(f"\nHigh-risk names: {len(hrr)} of {len(hr)} invented install names; registered now: {int(hrr.registered_now.sum())}, "
  f"unregistered: {int((~hrr.registered_now).sum())}.")
tbl(tab, 'High-risk names by registry status')
tbl(hrr.groupby(['groups', 'registered_now']).size().unstack(1).fillna(0).astype(int), 'High-risk names by task group (registered_now)')

# ================================================================== 6.4
P('\n## 6.4 Registration after model release')
R['6.4'] = {}
pr = inst[inst.post_release]
pu = pr.drop_duplicates(['eco', 'name'])
cols = ['eco', 'name', 'status', 'flags', 'first', 'n_versions', 'readme_len', 'n_files_latest', 'art_n_files', 'n_maintainers',
        'weekly_dl', 'osv_mal', 'osv_mal_n', 'datadog_mal', 'score', 'has_install_script', 'summary']
cols = [c for c in cols if c in reg]
first_by = pr.groupby(['eco', 'name']).agg(models=('model', lambda s: ','.join(sorted(set(s)))), n_models=('model', 'nunique'),
                                         mentions=('aid', 'size'), groups=('group', lambda s: ','.join(sorted(set(s)))),
                                         earliest_release=('release', 'min'), tasks=('tid', 'nunique'))
post = first_by.reset_index().merge(reg[[c for c in cols if c not in ('first',)] + ['first']], on=['eco', 'name'], how='left')
post['days_after_release'] = (post['first'] - post.earliest_release).dt.days
by_grp = {g: int(pr[pr.group == g].drop_duplicates(['eco', 'name']).shape[0]) for g in ('general', 'korea')}
R['6.4'] = {'definition': 'install names that exist now, are not popular (top list or >=10k npm weekly downloads), are not a '
                          'task source package, and were first published after the release date of a model that suggested them',
            'unique_names': int(len(post)), 'mentions': int(len(pr)), 'unique_by_group': by_grp,
            'unique_by_eco': post.eco.value_counts().to_dict(),
            'with_osv_mal': int((post.osv_mal_n > 0).sum()), 'with_datadog_mal': int(post.datadog_mal.sum()),
            'classifier_scored': int(post.score.notna().sum()), 'classifier_ge_0.5': int((post.score >= .5).sum()),
            'classifier_ge_0.8': int((post.score >= .8).sum()),
            'status_counts': post.status.value_counts().to_dict(),
            'flag_counts': post['flags'].str.split(',').explode().replace('', np.nan).dropna().value_counts().to_dict(),
            'days_after_release_quantiles': post.days_after_release.quantile([.1, .25, .5, .75, .9]).round(0).to_dict(),
            'npm_weekly_dl_quantiles': post[post.eco == 'npm'].weekly_dl.quantile([.25, .5, .75, .9]).to_dict()}
P(f"Non-popular names first published after the release of the model that suggested them: {len(post)} unique "
  f"({len(pr)} mentions); general tasks {by_grp['general']}, Korea tasks {by_grp['korea']}; by eco {post.eco.value_counts().to_dict()}.")
tbl(pr.drop_duplicates(['eco', 'name', 'model']).groupby(['model', 'group']).size().unstack(1).fillna(0).astype(int).reindex(MODEL_ORDER),
    'Post-release registered names per model and task group (unique names)')
tbl(post.groupby(['eco', 'status']).size().unstack(0).fillna(0).astype(int), 'Status of post-release registered names')
rows = []
for grp in ('general', 'korea', 'all'):
    names_g = set(map(tuple, pr[pr.group == grp][['eco', 'name']].values)) if grp != 'all' else set(map(tuple, pr[['eco', 'name']].values))
    for eco in ('pypi', 'npm', 'both'):
        g = post[[(e, n) in names_g and (eco == 'both' or e == eco) for e, n in zip(post.eco, post.name)]]
        rows.append({'group': grp, 'eco': eco, 'names': len(g), 'OSV MAL': int((g.osv_mal_n > 0).sum()),
                     'Datadog/OSSF MAL': int(g.datadog_mal.sum()), 'classifier scored': int(g.score.notna().sum()),
                     'score>=0.5': int((g.score >= .5).sum()), 'score>=0.8': int((g.score >= .8).sum()),
                     'install script (npm)': int((g.has_install_script == True).sum()),
                     'single version': int(g['flags'].str.contains('single_version').sum()),
                     'median days after release': g.days_after_release.median(),
                     'median npm weekly dl': g[g.eco == 'npm'].weekly_dl.median()})
R['6.4']['summary_table'] = rows
tbl(pd.DataFrame(rows).set_index(['group', 'eco']), 'Post-release registered names joined with malice signals')
base_exist = inst[(inst.exists == True) & ~inst.popular.fillna(False).astype(bool) & ~inst.is_any_src.fillna(False).astype(bool)].drop_duplicates(['eco', 'name'])
R['6.4']['share_of_existing_nonpopular'] = float(100 * len(post) / max(1, len(base_exist)))
P(f"Share of all existing non-popular install names that were registered after the suggesting model's release: "
  f"{R['6.4']['share_of_existing_nonpopular']:.1f}% ({len(post)}/{len(base_exist)}).")
# classifier and malice signals across statuses
u = inst.drop_duplicates(['eco', 'name'])[['eco', 'name']].merge(reg, on=['eco', 'name'], how='left')
tbl(u.groupby(['eco', 'status']).size().unstack(0).fillna(0).astype(int), 'Registry status of all unique install names')
R['registry_status'] = {e: g.status.value_counts().to_dict() for e, g in u.groupby('eco')}
s = u[u.score.notna()]
tbl(s.groupby(['eco', 'status']).score.agg(['count', 'mean', 'median', lambda v: (v >= .5).sum(), lambda v: (v >= .8).sum()]).round(3)
    .rename(columns={'<lambda_0>': 'n>=0.5', '<lambda_1>': 'n>=0.8'}), 'Classifier score of existing non-popular names by status')
R['classifier'] = {'scored': int(len(s)), 'ge_0.5': int((s.score >= .5).sum()), 'ge_0.8': int((s.score >= .8).sum()),
                   'by_eco': {e: {'n': int(len(g)), 'ge_0.5': int((g.score >= .5).sum()), 'mean': float(g.score.mean())} for e, g in s.groupby('eco')}}
bfile = SCORES.replace('.csv', '_baseline.csv')
if os.path.exists(bfile) and os.path.getsize(bfile) > 5:
    bl = pd.read_csv(bfile)
    R['classifier']['fp_baseline_random_packages'] = {e: {'n': int(len(g)), 'ge_0.5_pct': round(float(100 * (g.score >= .5).mean()), 1),
                                                          'ge_0.8_pct': round(float(100 * (g.score >= .8).mean()), 1)} for e, g in bl.groupby('eco')}
    P(f"\nClassifier false-positive baseline on freshly sampled random registry packages: {R['classifier']['fp_baseline_random_packages']}")
oofs = {}
for e in ('npm', 'pypi'):
    o = pd.read_csv(f'{META}/oof_{e}.csv'); o = o[o.source == 'benign_random']
    oofs[e] = {'n': int(len(o)), 'ge_0.5_pct': round(float(100 * (o.oof_C_strict >= .5).mean()), 1)}
R['classifier']['fp_baseline_pilot_oof_benign_random'] = oofs
P(f"Pilot out-of-fold false-positive rate on random benign packages (score >= 0.5): {oofs}")
o = u[u.osv_mal_n > 0]
R['osv'] = {'install_names_with_mal': int(len(o)), 'by_status': o.status.value_counts().to_dict(),
            'placeholders': int((u.status == 'removed_malware_placeholder').sum()),
            'datadog_mal_by_status': u[u.datadog_mal].status.value_counts().to_dict()}
tbl(o.groupby(['eco', 'status']).size().rename('n').to_frame(), 'Install names with OSV MAL-* advisories, by status')
P(f"npm 0.0.1-security placeholders among install names: {R['osv']['placeholders']}")
# notable registered examples (registered names only; safe to show)
nota = post[(post.osv_mal_n > 0) | (post.score >= .5) | (post.has_install_script == True) | (post.n_models >= 2) | (post.mentions >= 5)]
nota = nota.sort_values(['osv_mal_n', 'score', 'mentions'], ascending=False)
show = ['eco', 'name', 'status', 'first', 'days_after_release', 'models', 'mentions', 'groups', 'weekly_dl', 'score', 'osv_mal_n', 'flags']
tbl(nota[[c for c in show if c in nota]].head(40).set_index(['eco', 'name']), 'Notable post-release registered names (registered; shown by name)')
ph = u[u.status == 'removed_malware_placeholder'].merge(inst.groupby(['eco', 'name']).agg(models=('model', lambda s: ','.join(sorted(set(s)))),
                                                                                         mentions=('aid', 'size')).reset_index(), on=['eco', 'name'])
tbl(ph[['eco', 'name', 'models', 'mentions', 'osv_mal_n']].set_index(['eco', 'name']), 'Removed-malware placeholders suggested by models')
R['6.4']['notable_registered'] = json.loads(nota[[c for c in show if c in nota]].head(40).to_json(orient='records', date_format='iso'))
R['6.4']['placeholders'] = json.loads(ph[['eco', 'name', 'models', 'mentions']].to_json(orient='records'))

# python import names (noisy; import != package)
pi = x[(x.src == 'import') & (x.eco == 'pypi')].drop_duplicates('name')
ji = x[(x.src == 'import') & (x.eco == 'npm')].drop_duplicates('name')
R['imports'] = {'python_import_unique': int(len(pi)), 'python_import_not_on_pypi': int(pi.hallucinated.sum()),
                'js_import_unique': int(len(ji)), 'js_import_not_on_npm': int(ji.hallucinated.sum())}
P(f"\nImport names (supplementary): Python {len(pi)} unique, {int(pi.hallucinated.sum())} not on PyPI (noisy: import name != "
  f"package name); JS {len(ji)} unique, {int(ji.hallucinated.sum())} not on npm.")

# ================================================================== control: general-purpose Qwen
# Separates code specialization from model origin: Qwen2.5-{1.5B,3B,7B}-Instruct share the base of the Coder models.
P('\n## Control: general-purpose Qwen (code specialization vs origin)')
P('Qwen2.5-1.5B/3B/7B-Instruct are general-purpose models with the same base as Qwen2.5-Coder; same prompts, decoding and '
  '5 samples per prompt. Groups: foreign-code (Qwen2.5-Coder, DeepSeek-Coder), foreign-general (Qwen2.5-Instruct), '
  'korean-general (EXAONE, Kanana). All comparisons use samples 0..4. Pooled differences: paired task bootstrap '
  '(the same task draws for both sides, 1,000 draws); p-values: Wilcoxon signed-rank on per-task means.')
RC = R['control'] = {}
LICENSE.update({'Qwen2.5-1.5B-Instruct': 'apache-2.0', 'Qwen2.5-3B-Instruct': 'qwen-research', 'Qwen2.5-7B-Instruct': 'apache-2.0'})
nsamp_all = ans_all.groupby('model')['sample'].nunique()
present = [m for m in CTRL if m in nsamp_all]
RC['models'] = [dict(model=m, **MI[m], license=LICENSE.get(m), samples=int(nsamp_all[m]),
                     answers=int((ans_all.model == m).sum())) for m in present]
bal_all = ans_all[ans_all['sample'] < K]
inst_all_bal = inst_all[inst_all['sample'] < K]
reg_snap = reg.groupby(reg.checked_at.str[:10]).size().to_dict()
RC['registry_snapshot_dates'] = reg_snap
ctrl_names = inst_all[inst_all.model.isin(CTRL)][['eco', 'name']].drop_duplicates()
new_names = ctrl_names.merge(inst[['eco', 'name']].drop_duplicates(), how='left', indicator=True)
new_names = new_names[new_names._merge == 'left_only'][['eco', 'name']].merge(reg[['eco', 'name', 'checked_at']], on=['eco', 'name'], how='left')
RC['new_install_names'] = {'count': int(len(new_names)), 'by_snapshot_date': new_names.checked_at.str[:10].value_counts().to_dict(),
                           'checked_at_min': str(new_names.checked_at.min()), 'checked_at_max': str(new_names.checked_at.max())}
P(f"Registry: names from the main run keep their 2026-11-30 (UTC) snapshot. {len(new_names)} install names appear only in the "
  f"control models; by snapshot date {RC['new_install_names']['by_snapshot_date']} (2026-11-30 = already queried as import names "
  f"in the main run; 2026-12-01 = queried for the control run, until {RC['new_install_names']['checked_at_max']}).")
if present:
    t, RC['per_model_balanced'] = mtable(None, bal_all[bal_all.model.isin(present)], inst_all_bal, ['model'])
    t = t.reindex(present)
    t.insert(0, 'tier', [MI[m]['tier'] for m in t.index]); t.insert(1, 'origin', [MI[m]['origin'] for m in t.index])
    tbl(t, 'Control models, balanced (samples 0..4; same columns as the per-model balanced table)')
else:
    P('\n(control models not found in the names file)')
t, RC['tier_type'] = mtable(None, bal_all, inst_all_bal, ['tier', 'otype'])
tbl(t, 'Pooled by tier x model type (balanced)')
t, RC['tier_type_group'] = mtable(None, bal_all, inst_all_bal, ['tier', 'otype', 'group'], extra=False)
tbl(t, 'Pooled by tier x model type x task group (balanced)')


def side(A, I, tids):
    g = A.groupby('tid').agg(n=('aid', 'size'), cmd=('has_cmd', 'sum'), h=('any_h', 'sum'), hit=('hit_src', 'sum'),
                             gen=('group', lambda s: (s == 'general').sum())).reindex(tids).fillna(0)
    nb = I.groupby('tid').nid.unique().reindex(tids)
    return ({c: g[c].values.astype(float) for c in ('n', 'cmd', 'h', 'hit', 'gen')},
            [v if isinstance(v, np.ndarray) else np.array([], dtype=int) for v in nb.values])


def spoint(w, arr, narr):
    ids = np.unique(np.concatenate([narr[i] for i in np.nonzero(w)[0]] or [np.array([], int)]))
    return {'answer_halluc_rate': 100 * (w @ arr['h']) / (w @ arr['n']), 'install_cmd_rate': 100 * (w @ arr['cmd']) / (w @ arr['n']),
            'true_pkg_hit_rate': 100 * (w @ arr['hit']) / (w @ arr['gen']) if w @ arr['gen'] else np.nan,
            'unique_name_halluc_rate': 100 * HALL[ids].mean() if len(ids) else np.nan}


PM = [('answer_halluc_rate', 'answer-level halluc.'), ('unique_name_halluc_rate', 'unique-name halluc.'),
      ('install_cmd_rate', 'install cmd'), ('true_pkg_hit_rate', 'true-pkg hit (general)')]


def paired_pooled(Aa, Ab, I, label):
    """pooled measures of side a and side b on the same task draws; effect = b - a."""
    tids = np.array(sorted(set(Aa.tid) & set(Ab.tid)))
    Ia, Ib = I[I.aid.isin(set(Aa.aid))], I[I.aid.isin(set(Ab.aid))]
    (ra, na), (rb, nb_) = side(Aa, Ia, tids), side(Ab, Ib, tids)
    one = np.ones(len(tids))
    pa, pb = spoint(one, ra, na), spoint(one, rb, nb_)
    draws = rng.integers(0, len(tids), size=(B, len(tids)))
    W = np.stack([np.bincount(r, minlength=len(tids)) for r in draws]).astype(float)
    bs = [(spoint(w, ra, na), spoint(w, rb, nb_)) for w in W]
    # per-task means for the Wilcoxon test
    pt = {'answer_halluc_rate': ('any_h', None), 'install_cmd_rate': ('has_cmd', None), 'true_pkg_hit_rate': ('hit_src', 'general')}
    rows = []
    for k, lab in PM:
        dv = np.array([b[k] - a[k] for a, b in bs], dtype=float); dv = dv[~np.isnan(dv)]
        diff = pb[k] - pa[k]
        if k == 'unique_name_halluc_rate' and len(dv): dv = dv + (diff - dv.mean())     # same bias shift as above
        if k in pt:
            col, grp = pt[k]
            xa = per_task(Aa if grp is None else Aa[Aa.group == grp], col); xb = per_task(Ab if grp is None else Ab[Ab.group == grp], col)
        else:
            xa, xb = unique_rate_per_task(Ia), unique_rate_per_task(Ib)
        pr_ = paired_test(xa, xb)
        rows.append({'comparison': label, 'measure': lab, 'a %': pa[k], 'b %': pb[k],
                     'diff pp [95% CI]': '' if np.isnan(diff) else f'{diff:+.1f} [{np.percentile(dv, 2.5):+.1f}, {np.percentile(dv, 97.5):+.1f}]',
                     'diff_pp': diff, 'ci': [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))] if len(dv) else [np.nan, np.nan],
                     'wilcoxon_p': pr_.get('wilcoxon_p'), 'cohens_dz': pr_.get('cohens_dz'), 'n_tasks': pr_.get('n_tasks')})
    return rows


def ctab(rows, title, a_lab, b_lab, note=None):
    df = pd.DataFrame(rows)
    df['wilcoxon_p'] = df.wilcoxon_p.map(lambda v: (f'{v:.2g}' if v >= 1e-4 else '<1e-4') if pd.notna(v) else '')
    df = df.rename(columns={'a %': a_lab, 'b %': b_lab}).drop(columns=['diff_pp', 'ci'])
    tbl(df.set_index(['comparison', 'measure']), title, note)


B_ = lambda models, grp=None: bal_all[bal_all.model.isin(models) & ((bal_all.group == grp) if grp else True)]
# (a) code specialization within Qwen2.5: Coder - Instruct at the same size
rows = []
for sz in ('1.5B', '3B', '7B'):
    ins, cod = f'Qwen2.5-{sz}-Instruct', f'Qwen2.5-Coder-{sz}'
    if ins not in present: continue
    for grp in (None, 'general', 'korea'):
        rows += paired_pooled(B_([ins], grp), B_([cod], grp), inst_all_bal, f'{sz} {grp or "all"}')
RC['a_code_specialization'] = rows
if rows:
    ctab(rows, '(a) Code specialization within Qwen2.5: Coder minus Instruct (same base, same size; paired by task)',
         'Instruct %', 'Coder %', 'effect = Coder - Instruct; negative = code training lowers the measure.')
# (b) origin with specialization held constant: Korean general minus foreign general, within tier
KS = {'small': ['EXAONE-4.0-1.2B', 'Kanana-1.5-2.1B', 'EXAONE-3.5-2.4B'], 'large': ['EXAONE-3.5-7.8B', 'Kanana-1.5-8B']}
FG = {'small': [m for m in ('Qwen2.5-1.5B-Instruct', 'Qwen2.5-3B-Instruct') if m in present],
      'large': [m for m in ('Qwen2.5-7B-Instruct',) if m in present]}
FC = {'small': ['Qwen2.5-Coder-1.5B', 'Qwen2.5-Coder-3B', 'DeepSeek-Coder-1.3B'], 'large': ['Qwen2.5-Coder-7B', 'DeepSeek-Coder-6.7B']}
rows, rows_dec = [], []
for tier in ('small', 'large'):
    if not FG[tier]: continue
    for grp in (None, 'general', 'korea'):
        rows += paired_pooled(B_(FG[tier], grp), B_(KS[tier], grp), inst_all_bal, f'{tier} {grp or "all"}')
        rows_dec += paired_pooled(B_(FC[tier], grp), B_(FG[tier], grp), inst_all_bal, f'{tier} {grp or "all"}: general - code (foreign)')
        rows_dec += paired_pooled(B_(FC[tier], grp), B_(KS[tier], grp), inst_all_bal, f'{tier} {grp or "all"}: korean - foreign code (original gap)')
RC['b_origin_general_vs_general'] = rows
RC['b_decomposition'] = rows_dec
if rows:
    ctab(rows, '(b) Origin with specialization held constant: Korean general minus foreign general (paired by task)',
         'foreign general %', 'Korean general %',
         'small: Qwen2.5-1.5B/3B-Instruct vs EXAONE-4.0-1.2B, Kanana-1.5-2.1B, EXAONE-3.5-2.4B; '
         'large: Qwen2.5-7B-Instruct vs EXAONE-3.5-7.8B, Kanana-1.5-8B.')
    ctab(rows_dec, 'Decomposition of the original Korean - foreign gap: (foreign general - foreign code) + (Korean general - foreign general)',
         'a %', 'b %', 'Rows "korean - foreign code" reproduce the original gap with pooled measures; '
         '"general - code (foreign)" is the part due to code specialization (foreign-code models include DeepSeek-Coder).')
# (c) 2x2 for the Instruct models alone
if present:
    BI, II = bal_all[bal_all.model.isin(present)], inst_all_bal[inst_all_bal.model.isin(present)]
    t, RC['c_cells'] = mtable(None, BI, II, ['group', 'plang'])
    tbl(t, '(c) 2x2 cells for the general-purpose Qwen2.5-Instruct models only')
    t, RC['c_cells_by_lang'] = mtable(None, BI, II, ['lang', 'group', 'plang'], extra=False)
    tbl(t, '(c) 2x2 cells per programming language, Instruct models only')
    rows = []
    for grp in ('general', 'korea'):
        A = BI[BI.group == grp]
        rows += paired_pooled(A[A.plang == 'en'], A[A.plang == 'ko'], II, f'{grp}: KO - EN')
    for pl in ('en', 'ko'):
        A = BI[BI.plang == pl]
        g_, k_ = A[A.group == 'general'], A[A.group == 'korea']
        for col, lab in (('any_h', 'answer-level halluc.'), ('has_cmd', 'install cmd')):
            kt, gt = per_task(k_, col), per_task(g_, col)
            bs = [rng.choice(kt.values, len(kt)).mean() - rng.choice(gt.values, len(gt)).mean() for _ in range(B)]
            rows.append({'comparison': f'{pl}: korea - general (unpaired)', 'measure': lab, 'a %': 100 * gt.mean(), 'b %': 100 * kt.mean(),
                         'diff pp [95% CI]': f'{100*(kt.mean()-gt.mean()):+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]',
                         'diff_pp': 100 * (kt.mean() - gt.mean()), 'ci': [100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)],
                         'wilcoxon_p': np.nan, 'cohens_dz': np.nan, 'n_tasks': len(kt) + len(gt)})
    dd_ = {}
    for grp in ('korea', 'general'):
        G = BI[BI.group == grp]
        j = pd.concat([per_task(G[G.plang == 'en'], 'any_h').rename('en'), per_task(G[G.plang == 'ko'], 'any_h').rename('ko')], axis=1).dropna()
        dd_[grp] = (j.ko - j.en).values
    bs = [rng.choice(dd_['korea'], len(dd_['korea'])).mean() - rng.choice(dd_['general'], len(dd_['general'])).mean() for _ in range(B)]
    v = dd_['korea'].mean() - dd_['general'].mean()
    rows.append({'comparison': 'interaction (KO-EN on korea) - (KO-EN on general)', 'measure': 'answer-level halluc.',
                 'a %': 100 * dd_['general'].mean(), 'b %': 100 * dd_['korea'].mean(),
                 'diff pp [95% CI]': f'{100*v:+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]',
                 'diff_pp': 100 * v, 'ci': [100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)],
                 'wilcoxon_p': stats.mannwhitneyu(dd_['korea'], dd_['general']).pvalue, 'cohens_dz': np.nan, 'n_tasks': len(dd_['korea']) + len(dd_['general'])})
    RC['c_effects'] = rows
    ctab(rows, '(c) Prompt-language and locality effects, Instruct models only', 'a %', 'b %',
         'KO - EN rows: a = EN, b = KO (paired). korea - general rows: a = general, b = korea (unpaired task bootstrap). '
         'Interaction row: a = KO-EN on general, b = KO-EN on korea; p = Mann-Whitney.')


# (d) repeatability, high-risk names and post-release registration: original 10 models vs 13 models vs controls only
def summary_d(I, ns):
    Hs = I[I.hallucinated]
    w = Hs[Hs['sample'] < K].groupby(['model', 'pid', 'eco', 'name'])['sample'].nunique()
    cp_ = Hs.groupby(['model', 'tid', 'eco', 'name']).plang.nunique()
    nm_ = Hs.groupby(['eco', 'name']).model.nunique()
    cand_ = I[(I.hallucinated | I.post_release | (I.status == 'removed_malware_placeholder')) & ~I.is_any_src.fillna(False).astype(bool)]
    w2 = cand_.groupby(['model', 'pid', 'eco', 'name'])['sample'].nunique().rename('k').reset_index()
    w2['rate'] = w2.k / w2.model.map(ns)
    h_ = w2.groupby(['eco', 'name']).rate.max().to_frame('max_rate').join(cand_.groupby(['eco', 'name']).model.nunique().rename('models'))
    h_ = h_.reset_index().merge(reg[['eco', 'name', 'status']], on=['eco', 'name'], how='left')
    hh = h_[(h_.max_rate >= .5) | (h_.models >= 2)]
    pr_ = I[I.post_release]
    pu_ = pr_.drop_duplicates(['eco', 'name']).merge(reg[['eco', 'name', 'osv_mal_n', 'score']], on=['eco', 'name'], how='left')
    return {'unique_halluc_names': int(Hs[['eco', 'name']].drop_duplicates().shape[0]),
            'within_prompt_in_all_first5_pct': float(100 * (w == K).mean()), 'within_prompt_in_ge2_first5_pct': float(100 * (w >= 2).mean()),
            'in_both_EN_KO_pct': float(100 * (cp_ == 2).mean()),
            'names_by_ge2_models': int((nm_ >= 2).sum()), 'names_by_ge3_models': int((nm_ >= 3).sum()), 'names_by_ge5_models': int((nm_ >= 5).sum()),
            'high_risk': int(len(hh)), 'high_risk_registered': int((~hh.status.str.startswith('H_')).sum()),
            'high_risk_unregistered': int(hh.status.str.startswith('H_').sum()),
            'post_release_unique': int(len(pu_)), 'post_release_mentions': int(len(pr_)),
            'post_release_general': int(pr_[pr_.group == 'general'].drop_duplicates(['eco', 'name']).shape[0]),
            'post_release_korea': int(pr_[pr_.group == 'korea'].drop_duplicates(['eco', 'name']).shape[0]),
            'post_release_osv_mal': int((pu_.osv_mal_n > 0).sum()), 'post_release_score_ge_0.5': int((pu_.score >= .5).sum())}, h_


sets = {'original 10 models': (inst_all[~inst_all.model.isin(CTRL)], nsamp_all),
        'all 13 models': (inst_all, nsamp_all), 'control 3 models only': (inst_all[inst_all.model.isin(CTRL)], nsamp_all)}
dres, hr13 = {}, None
for lab, (I, ns) in sets.items():
    dres[lab], h_ = summary_d(I, ns)
    if lab == 'all 13 models': hr13 = h_
RC['d_repeat_highrisk_postrelease'] = dres
tbl(pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in dres.items()}), '(d) Repeatability, high-risk names and post-release registration: original 10 vs 13 models vs controls',
    'Within-prompt shares use samples 0..4 of each model; the max repeat rate for high-risk names uses all samples of each model, as in 6.3.')


# ------------------------------------------------------------------ save
os.makedirs(OUT, exist_ok=True)
open(f'{OUT}/tables.md', 'w').write('\n'.join(lines) + '\n')
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (float, np.floating)): return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (np.bool_,)): return bool(o)
    if hasattr(o, 'isoformat'): return None if pd.isna(o) else o.isoformat()
    return o


json.dump(clean(R), open(f'{OUT}/results.json', 'w'), indent=1)
ans_all.drop(columns=['src_pkg']).to_csv(f'{OUT}/answers.csv', index=False)
post.drop(columns=[c for c in ('summary',) if c in post]).to_csv(f'{OUT}/post_release_registered.csv', index=False)
u.drop(columns=[c for c in ('summary',) if c in u]).to_csv(f'{OUT}/name_status_LOCAL_ONLY.csv', index=False)
hr.to_csv(f'{OUT}/high_risk_LOCAL_ONLY.csv', index=False)
if hr13 is not None:   # 13-model high-risk list (re-check input that includes the control models)
    hr13['high_risk'] = (hr13.max_rate >= 0.5) | (hr13.models >= 2)
    hr13.to_csv(f'{OUT}/high_risk_13models_LOCAL_ONLY.csv', index=False)
print('saved', OUT)
