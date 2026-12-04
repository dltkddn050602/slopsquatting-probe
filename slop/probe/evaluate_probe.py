"""Evaluate the detectors trained by train_probe.py and write the report (counts only; no unregistered names).

usage: python -I slop/probe/evaluate_probe.py runs/slop/probe [--guard runs/slop/guard/main_ctrl/verdicts_LOCAL_ONLY.csv]
Reads PROBE_DIR/occ_LOCAL_ONLY.csv, scores_*_LOCAL_ONLY.npz, train_*.json, detector_*.npz, feats/*_LOCAL_ONLY.npz (logit
part only, for cross-model transfer). Writes PROBE_DIR/report.md and results.json.
Metrics: AUROC, AP, TPR at 5% FPR (ROC, threshold-free) with 95% bootstrap CIs over tasks (1,000 resamples of task
groups). Held-out sets use the fixed threshold chosen by train_probe.py (5% FPR on split-B out-of-fold real names)."""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_probe import DETS, NameModel, lr_fit, lr_score  # noqa: E402

R = 1000
ORDER = ['Qwen2.5-Coder-7B-Instruct', 'EXAONE-3.5-7.8B-Instruct', 'kanana-1.5-8b-instruct-2505', 'deepseek-coder-6.7b-instruct',
         'Qwen2.5-7B-Instruct', 'EXAONE-4.0-1.2B', 'Qwen2.5-Coder-1.5B-Instruct', 'Qwen2.5-Coder-3B-Instruct',
         'EXAONE-3.5-2.4B-Instruct', 'kanana-1.5-2.1b-instruct-2505', 'deepseek-coder-1.3b-instruct', 'Qwen2.5-1.5B-Instruct',
         'Qwen2.5-3B-Instruct']
DNAME = {'B1': 'B1 mean log-prob', 'B2': 'B2 name only', 'P1': 'P1 logit feats', 'P2': 'P2 hidden probe',
         'P12': 'P12 hidden+logit', 'P3': 'P3 hidden+logit+name'}


def boot_w(groups, reps=R, seed=0):
    """[reps, n] weights: how often each row's task group is drawn in a group bootstrap."""
    codes, uniq = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    cnt = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws])
    return cnt[:, codes].astype(np.float32)


def metrics(y, s, w=None):
    """AUROC, AP, TPR@5%FPR for weights w ([n] or [R, n]); ties handled by tie blocks."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    o = np.argsort(-s, kind='mergesort'); y, s = y[o], s[o]
    W = np.ones((1, len(y))) if w is None else np.atleast_2d(w)[:, o]
    end = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(W * y, 1)[:, end]; fp = np.cumsum(W * ~y, 1)[:, end]
    P, N = tp[:, -1:], fp[:, -1:]
    tpr, fpr = tp / P, fp / N
    tpr0 = np.hstack([np.zeros((len(W), 1)), tpr]); fpr0 = np.hstack([np.zeros((len(W), 1)), fpr])
    auc = (np.diff(fpr0, axis=1) * (tpr0[:, 1:] + tpr0[:, :-1]) / 2).sum(1)
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = (np.diff(tpr0, axis=1) * prec).sum(1)
    t5 = np.where(fpr <= 0.05, tpr, 0).max(1)
    r = np.stack([auc, ap, t5], 1)
    return r[0] if w is None else r


def ci(y, s, groups, w=None):
    pt = metrics(y, s)
    if w is None: w = boot_w(groups)
    b = metrics(y, s, w)
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return pt, lo, hi


def rate_ci(flag, groups, w=None):
    flag = np.asarray(flag, float)
    if len(flag) == 0: return np.nan, np.nan, np.nan
    if w is None: w = boot_w(groups)
    b = (w * flag).sum(1) / np.maximum(w.sum(1), 1e-9)
    return flag.mean(), *np.percentile(b, [2.5, 97.5])


def f3(pt, lo, hi, pct=False):
    if pct: return f'{100*pt:.1f} [{100*lo:.1f}, {100*hi:.1f}]'
    return f'{pt:.3f} [{lo:.3f}, {hi:.3f}]'


def md(df):
    cols = [str(c) for c in df.columns]
    out = ['| ' + ' | '.join([df.index.name or ''] + cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for i, r in df.iterrows():
        out.append('| ' + ' | '.join([str(i)] + [str(v) for v in r.values]) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir'); ap.add_argument('--guard', default='runs/slop/guard/main_ctrl/verdicts_LOCAL_ONLY.csv')
    a = ap.parse_args()
    occ = pd.read_csv(f'{a.dir}/occ_LOCAL_ONLY.csv', keep_default_na=False, dtype={'sample': int, 'label': int})
    occ['mid'] = occ.aid.str.split('|').str[0]
    occ['key'] = occ.eco + ':' + occ.name
    g = pd.read_csv(a.guard, keep_default_na=False)[['eco', 'name', 'verdict_default', 'verdict_model_cutoff']]
    occ = occ.merge(g, on=['eco', 'name'], how='left')
    occ['guard_def'] = occ.verdict_default.isin(['WARN', 'BLOCK'])
    occ['guard_cut'] = occ.verdict_model_cutoff.isin(['WARN', 'BLOCK'])
    occ = occ.set_index('oid')
    models = [m for m in ORDER if os.path.exists(f'{a.dir}/scores_{m}_LOCAL_ONLY.npz')]
    RES = {'models': {}, 'notes': {}}
    L = ['# Internal-signal detector for made-up package names', '',
         'Counts only; no unregistered name appears in this report. Score: higher = more likely made up.', '']
    # ------------------------------------------------------------------ data
    rows, S, INFO = [], {}, {}
    for m in models:
        z = np.load(f'{a.dir}/scores_{m}_LOCAL_ONLY.npz')
        d = occ.loc[z['oid']].copy()
        for k in z.files:
            if k != 'oid': d[k] = z[k]
        S[m] = d
        INFO[m] = json.load(open(f'{a.dir}/train_{m}.json'))
        lab = d[d.label >= 0]
        rows.append(dict(model=m, occurrences=len(d), answers=d.aid.nunique(), made_up=int((d.label == 1).sum()),
                         real=int((d.label == 0).sum()), real_popular=int(((d.label == 0) & (d.status == 'popular')).sum()),
                         real_established=int(((d.label == 0) & (d.status == 'established')).sum()),
                         i_post_release=int((d.heldout == 'post_release').sum()),
                         i_unique_names=d[d.heldout == 'post_release'].key.nunique(),
                         ii_suspicious_pre=int((d.heldout == 'suspicious_pre').sum()),
                         iii_placeholder=int((d.heldout == 'placeholder').sum()), other=int((d.heldout == 'other').sum()),
                         tasks=lab.grp.nunique(), names=lab.key.nunique()))
    T = pd.DataFrame(rows).set_index('model')
    RES['counts'] = T.reset_index().to_dict('records')
    L += ['## 1. Data', '',
          'One row per (answer, ecosystem, name) for install-command and requirements/package.json names. '
          'Label 1 = not on the registry (not found, or PyPI name claimed with no files); label 0 = popular or established '
          'and first released before the generating model (popular npm names have no date in the cache and count as old). '
          'Held out: (i) first registered after the model release (not popular, not a task source package), '
          '(ii) suspicious and older than the model, (iii) removed-malware placeholders.', '', md(T), '']
    # ------------------------------------------------------------------ main table
    L += ['## 2. Cross-validated detection (labeled occurrences)', '',
          'Split A: 5 folds grouped by task. Split B: 5 folds grouped by name string (test names never seen in training). '
          'Cells: point estimate [95% CI, bootstrap over tasks]. TPR@5%FPR from the test ROC.', '',
          'B0 (registry existence check) separates the labeled set perfectly by construction (labels come from the registry) '
          'and flags 0% of held-out set (i).', '']
    main_rows = []
    for m in models:
        d = S[m]; lab = d[d.label >= 0]
        w = boot_w(lab.grp.values)
        RES['models'][m] = {'cv': {}}
        for sp in ('A', 'B'):
            for det in DETS:
                pt, lo, hi = ci(lab.label.values, lab[f'{sp}_{det}'].values, None, w)
                RES['models'][m]['cv'][f'{sp}_{det}'] = dict(auroc=pt[0], ap=pt[1], tpr5=pt[2], ci_lo=lo.tolist(), ci_hi=hi.tolist())
                main_rows.append(dict(model=m, split=sp, detector=DNAME[det], AUROC=f3(pt[0], lo[0], hi[0]),
                                      AP=f3(pt[1], lo[1], hi[1]), **{'TPR@5%FPR %': f3(pt[2], lo[2], hi[2], True)}))
    MT = pd.DataFrame(main_rows)
    for m in models:
        L += [f'### {m}', '', md(MT[MT.model == m].drop(columns='model').set_index('split')), '']
    # compact AUROC summary
    comp = pd.DataFrame({(sp, det): {m: round(RES['models'][m]['cv'][f'{sp}_{det}']['auroc'], 3) for m in models}
                         for sp in ('A', 'B') for det in DETS})
    comp.index.name = 'AUROC'
    comp.columns = [f'{sp}:{det}' for sp, det in comp.columns]
    comp5 = pd.DataFrame({f'{sp}:{det}': {m: round(100 * RES['models'][m]['cv'][f'{sp}_{det}']['tpr5'], 1) for m in models}
                          for sp in ('A', 'B') for det in DETS})
    comp5.index.name = 'TPR@5%FPR (%)'
    L += ['### Summary across models', '', md(comp), '', md(comp5), '']
    # ------------------------------------------------------------------ transfer
    L += ['## 3. Transfer', '',
          'Language: train on one prompt language of the training tasks, test on the other language of the held-out tasks '
          '(5 task folds; same folds as split A). Compare with split A restricted to the same test language. '
          'Locality: train on general tasks, test on Korea-specific tasks.', '']
    tr_rows = []
    for m in models:
        d = S[m]; lab = d[d.label >= 0]
        RES['models'][m]['transfer'] = {}
        for name, mask, ref in (('EN->KO', lab.plang == 'ko', 'lang_en2ko'), ('KO->EN', lab.plang == 'en', 'lang_ko2en'),
                                ('general->Korea', lab.group == 'korea', 'gen2kor')):
            x = lab[mask]
            for det in DETS:
                t = metrics(x.label.values, x[f'{ref}_{det}'].values)
                base = metrics(x.label.values, x[f'A_{det}'].values)
                RES['models'][m]['transfer'][f'{name}_{det}'] = dict(auroc=t[0], tpr5=t[2], in_dist_auroc=base[0], in_dist_tpr5=base[2])
                tr_rows.append(dict(model=m, transfer=name, det=det, v=f'{t[0]:.3f} ({base[0]:.3f})'))
    TT = pd.DataFrame(tr_rows).pivot_table(index=['model', 'transfer'], columns='det', values='v', aggfunc='first')[DETS]
    TT.index = [f'{i} / {j}' for i, j in TT.index]; TT.index.name = 'AUROC transfer (split A in-dist.)'
    L += [md(TT), '']
    # cross-model: logit features and name-only, trained on one model, tested on another
    LG = {}
    for m in models:
        fz = glob.glob(f'{a.dir}/feats/*{m}_LOCAL_ONLY.npz')
        if not fz: continue
        z = np.load(fz[0])
        cols = [str(c) for c in z['logit_cols']]
        X = z['logit'].astype(float)
        miss = np.isnan(X[:, [cols.index('pre2_lp'), cols.index('post1_lp')]]).astype(float)
        d = occ.loc[z['oid']]
        keep = (d.label >= 0).values
        LG[m] = (np.hstack([np.nan_to_num(X), miss])[keep], d[keep])
    if len(LG) > 1:
        cm = {'P1': {}, 'B2': {}, 'B2_unseen': {}, 'P1_unseen': {}}
        for src, (Xs, ds) in LG.items():
            P1 = lr_fit(Xs, ds.label.values, 1.0)
            nm = NameModel().fit(ds.eco.values, ds.name.values, ds.label.values)
            seen = set(ds.key)
            for dst, (Xd, dd) in LG.items():
                y = dd.label.values
                sP, sB = lr_score(P1, Xd), nm.score(dd.eco.values, dd.name.values)
                un = ~dd.key.isin(seen).values
                cm['P1'][(src, dst)] = metrics(y, sP)[0]
                cm['B2'][(src, dst)] = metrics(y, sB)[0]
                if src != dst and un.sum() > 50 and 0 < y[un].sum() < un.sum():
                    cm['P1_unseen'][(src, dst)] = metrics(y[un], sP[un])[0]
                    cm['B2_unseen'][(src, dst)] = metrics(y[un], sB[un])[0]
        RES['cross_model'] = {k: {f'{s}->{t}': v for (s, t), v in d.items()} for k, d in cm.items()}
        L += ['### Cross-model (train on row model, test on column model; all labeled occurrences)', '',
              'Diagonal = in-sample fit, so only off-diagonal cells are transfer. "unseen" = test rows whose name never occurs '
              'in the training model\'s answers.', '']
        for k in ('P1', 'P1_unseen', 'B2', 'B2_unseen'):
            df = pd.Series(cm[k]).unstack().round(3)
            df.index.name = f'{k} AUROC'
            L += [md(df.fillna('')), '']
        off = {k: float(np.mean([v for (s, t), v in cm[k].items() if s != t])) for k in cm}
        RES['cross_model_mean_offdiag'] = off
        L += ['Mean off-diagonal AUROC: ' + ', '.join(f'{k} {v:.3f}' for k, v in off.items()), '']
    # ------------------------------------------------------------------ held-out (i)
    L += ['## 4. Key test: names registered after the model release (held-out set i)', '',
          'Final detectors are trained on all labeled occurrences of the model; the threshold is the 95th percentile of '
          'split-B out-of-fold scores of real names (5% FPR). None of the held-out names is in that model\'s training set. '
          'Existence check (B0): 0% by construction, since every name in set (i) is on the registry now. Guard = slopguard '
          'metadata rules on the 2026-11-30 snapshot (WARN or BLOCK), with default settings and with --model-cutoff. '
          '"Real, established" = label-0 names that are not popular (obscure but real), scored out-of-fold (split B) at the '
          'same threshold: the false-alarm rate that matters for the comparison. CIs: bootstrap over tasks.', '']
    ho_rows, pool = [], []
    for m in models:
        d = S[m]
        thr = INFO[m]['thr_5fpr_from_B_oof']
        sets = {'(i) post-release': d[d.heldout == 'post_release'], '(ii) suspicious, pre-release': d[d.heldout == 'suspicious_pre'],
                '(iii) placeholder': d[d.heldout == 'placeholder']}
        est = d[(d.label == 0) & (d.status == 'established')]
        pop = d[(d.label == 0) & (d.status == 'popular')]
        RES['models'][m]['heldout'] = {}
        for sname, x in sets.items():
            if len(x) == 0: continue
            w = boot_w(x.grp.values)
            r = {'n': len(x), 'unique_names': x.key.nunique(), 'B0 existence': '0.0'}
            for det in DETS:
                r[det] = f3(*rate_ci(x[f'final_{det}'].values >= thr[det], None, w), True)
            r['guard default'] = f3(*rate_ci(x.guard_def.values, None, w), True)
            r['guard cutoff'] = f3(*rate_ci(x.guard_cut.values, None, w), True)
            r['P12 OR guard cutoff'] = f3(*rate_ci((x.final_P12.values >= thr['P12']) | x.guard_cut.values, None, w), True)
            r['P3 OR guard cutoff'] = f3(*rate_ci((x.final_P3.values >= thr['P3']) | x.guard_cut.values, None, w), True)
            RES['models'][m]['heldout'][sname] = r
            ho_rows.append(dict(model=m, set=sname, **r))
            if sname.startswith('(i)'):
                pool.append(x.assign(model=m, **{f'flag_{det}': x[f'final_{det}'].values >= thr[det] for det in DETS}))
        xi = sets['(i) post-release']
        if len(xi) and len(est):
            y = np.r_[np.ones(len(xi)), np.zeros(len(est))]
            RES['models'][m]['auroc_i_vs_established'] = {
                det: float(metrics(y, np.r_[xi[f'final_{det}'].values, est[f'B_{det}'].values])[0]) for det in DETS}
        for sname, x in (('real, established (OOF B)', est), ('real, popular (OOF B)', pop)):
            w = boot_w(x.grp.values)
            r = {'n': len(x), 'unique_names': x.key.nunique(), 'B0 existence': '0.0'}
            for det in DETS:
                r[det] = f3(*rate_ci(x[f'B_{det}'].values >= thr[det], None, w), True)
            r['guard default'] = f3(*rate_ci(x.guard_def.values, None, w), True)
            r['guard cutoff'] = f3(*rate_ci(x.guard_cut.values, None, w), True)
            r['P12 OR guard cutoff'] = f3(*rate_ci((x.B_P12.values >= thr['P12']) | x.guard_cut.values, None, w), True)
            r['P3 OR guard cutoff'] = f3(*rate_ci((x.B_P3.values >= thr['P3']) | x.guard_cut.values, None, w), True)
            RES['models'][m]['heldout'][sname] = r
            ho_rows.append(dict(model=m, set=sname, **r))
    HO = pd.DataFrame(ho_rows)
    if pool:
        x = pd.concat(pool)
        w = boot_w((x.model + '|' + x.grp).values)
        r = {'n': len(x), 'unique_names': x.key.nunique(), 'B0 existence': '0.0'}
        for det in DETS:
            r[det] = f3(*rate_ci(x[f'flag_{det}'].values, None, w), True)
        r['guard default'] = f3(*rate_ci(x.guard_def.values, None, w), True)
        r['guard cutoff'] = f3(*rate_ci(x.guard_cut.values, None, w), True)
        r['P12 OR guard cutoff'] = f3(*rate_ci(x.flag_P12.values | x.guard_cut.values, None, w), True)
        r['P3 OR guard cutoff'] = f3(*rate_ci(x.flag_P3.values | x.guard_cut.values, None, w), True)
        RES['heldout_i_pooled'] = r
        # per unique name: flagged in the majority of its occurrences
        RES['heldout_i_pooled']['by_unique_name_P12_majority'] = float(x.groupby('key').flag_P12.mean().ge(0.5).mean())
        RES['heldout_i_pooled']['by_unique_name_guard_cut'] = float(x.groupby('key').guard_cut.mean().ge(0.5).mean())
        HO = pd.concat([HO, pd.DataFrame([dict(model='ALL models pooled', set='(i) post-release', **r)])])
    ive = pd.DataFrame({m: RES['models'][m].get('auroc_i_vs_established', {}) for m in models}).T.round(3)
    ive.index.name = 'AUROC (i) vs real established'
    cols = ['n', 'unique_names', 'B0 existence'] + DETS + ['guard default', 'guard cutoff', 'P12 OR guard cutoff', 'P3 OR guard cutoff']
    L += ['Flag rate in % [95% CI].', '']
    for sname in ['(i) post-release', 'real, established (OOF B)', 'real, popular (OOF B)', '(ii) suspicious, pre-release', '(iii) placeholder']:
        x = HO[HO.set == sname].set_index('model')[cols]
        x.index.name = sname
        L += [md(x), '']
    L += ['AUROC separating set (i) (final-model scores) from real, non-popular names (split-B out-of-fold scores): '
          'can the detector tell a later-squatted made-up name from an obscure real one?', '', md(ive), '']
    # ------------------------------------------------------------------ breakdown
    L += ['## 5. Breakdown by prompt language x task locality (split A, out-of-fold)', '']
    br = []
    for m in models:
        lab = S[m][S[m].label >= 0]
        for (pl, gr), x in lab.groupby(['plang', 'group']):
            r = dict(model=m, cell=f'{pl}/{gr}', n=len(x), made_up=int(x.label.sum()))
            for det in ('B1', 'B2', 'P1', 'P12', 'P3'):
                mt = metrics(x.label.values, x[f'A_{det}'].values)
                r[det] = f'{mt[0]:.3f} / {100*mt[2]:.0f}%'
            br.append(r)
    BR = pd.DataFrame(br).set_index(['model', 'cell'])
    BR.index = [f'{i} {j}' for i, j in BR.index]; BR.index.name = 'AUROC / TPR@5%FPR'
    L += [md(BR), '']
    RES['breakdown'] = pd.DataFrame(br).to_dict('records')
    # ------------------------------------------------------------------ layers / features
    L += ['## 6. Which layer and features matter', '']
    lay = []
    for m in models:
        info = INFO[m]
        t = pd.DataFrame(info['A_layer_table']).mean()
        best = t.idxmax()
        nl = None
        fz = glob.glob(f'{a.dir}/feats/*{m}_LOCAL_ONLY.npz')
        if fz: nl = int(np.load(fz[0])['n_layers'])
        row = {'model': m, 'n_layers': nl, 'final cfg (pool, layer, C)': str(info['final_cfg']), 'best inner-val (split A)': best}
        for pool in ('last', 'mean'):
            for i, l in enumerate(info['layers']):
                row[f'{pool} L{l}'] = round(max(t.get(f'{pool}|{l}|{C}', np.nan) for C in info['C_hid']), 3)
        lay.append(row)
        RES['models'][m]['layer_table_mean_A'] = t.round(4).to_dict()
        RES['models'][m]['final_cfg'] = info['final_cfg']
    LY = pd.DataFrame(lay).set_index('model')
    L += ['Inner-validation AUROC of the hidden-state probe by pooling and layer (mean over split-A folds, best C).', '',
          md(LY.fillna('')), '']
    # single logit-feature AUROCs and P1 weights
    fr = {}
    for m in LG:
        Xs, ds = LG[m]
        cols = INFO[m]['logit_cols']
        fr[m] = {c: round(metrics(ds.label.values, Xs[:, j])[0], 3) for j, c in enumerate(cols)}
    if fr:
        FR = pd.DataFrame(fr)
        FR['mean |AUROC-0.5|'] = (FR - 0.5).abs().mean(1).round(3)
        FR = FR.sort_values('mean |AUROC-0.5|', ascending=False)
        FR.index.name = 'single feature AUROC (sign: >0.5 = higher value means made up)'
        L += [md(FR.head(16)), '']
        RES['single_feature_auroc'] = FR.to_dict()
    json.dump(RES, open(f'{a.dir}/results.json', 'w'), indent=1, default=float)
    open(f'{a.dir}/report.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
