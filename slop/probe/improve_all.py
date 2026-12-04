"""All follow-up signals for one generating model, stacked, plus a static popular-package allowlist. CPU only.

usage: python improve_all.py MODEL_ID OCC_CSV FEATS_NPZ TRAIN_JSON SELFCHECK_NPZ POPULAR_DIR OUT_DIR [--jobs 5]

First-stage probes (logistic regression, train_probe.py's layer / pooling / C):
  P12  hidden state while the model writes the name + logit features
  SC   hidden state when the model is asked "Is there a package named X on PyPI/npm?" + its Yes/No log-odds
Stage 2 (logistic regression on inner out-of-fold first-stage scores) adds
  cons    share of the model's other samples for the same prompt / same task in the other language with the same name
  xmodel  share of the other generating models that suggest the same name for the same task
Detectors: P12, SC0 (training-free -logodds), SC, P12+SC, P12+SC+cons, ALL (= P12+SC+cons+xmodel).
Operating points: TPR at FPR 5% / 10% over all real-package samples; with the allowlist (names on the static popular
lists in POPULAR_DIR are never flagged) TPR at 5% overall FPR and the FPR that leaves on non-popular real packages.
Labels: paper and time schemes of improve.py. Output: OUT_DIR/improve_all_<model>.json (aggregates only)."""
import argparse, json, os, re, sys, time
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_probe import load, folds_of, lr_fit, lr_score, hid, short_of  # noqa: E402
from improve import consistency, cross_model, tpr_at  # noqa: E402


def norm(eco, n):
    return re.sub(r'[-_.]+', '-', n).lower() if eco == 'pypi' else n.lower()


def popular_set(d):
    s = set()
    for eco in ('npm', 'pypi'):
        with open(os.path.join(d, f'popular_{eco}.txt'), encoding='utf-8') as f:
            s |= {(eco, norm(eco, l.strip())) for l in f if l.strip() and not l.startswith('#')}
    return s


def fit_score(X, y, C, tr, te):
    return lr_score(lr_fit(X[tr], y[tr], C), X[te])


STACKS = {'P12+SC': (['P12', 'SC'], []), 'P12+SC+cons': (['P12', 'SC'], ['cons']),
          'ALL': (['P12', 'SC'], ['cons', 'xmodel']), 'P12+cons+xmodel': (['P12'], ['cons', 'xmodel'])}


def one_fold(blocks, C, y, lab, groups, extra, tr_all, te_all, seed):
    tr = tr_all & lab
    idx = np.where(tr)[0]
    g = folds_of(groups[idx], 3, seed + 1)
    te_s, inner = {}, {}
    for b, X in blocks.items():
        te_s[b] = fit_score(X, y, C, tr, te_all)
        inner[b] = np.zeros(len(idx))
        for k in range(3):
            inner[b][g == k] = fit_score(X, y, C, idx[g != k], idx[g == k])
    out = {}
    for name, (bs, es) in STACKS.items():
        A_tr = np.column_stack([inner[b] for b in bs] + [extra[e][idx] for e in es])
        A_te = np.column_stack([te_s[b] for b in bs] + [extra[e][te_all] for e in es])
        st2 = LogisticRegression(C=1.0, max_iter=1000).fit(A_tr, y[idx])
        out[name] = st2.decision_function(A_te)
    return te_all, te_s, out


def main():
    ap = argparse.ArgumentParser()
    for k in ('model', 'occ', 'feats', 'train_json', 'sc', 'popular', 'out'):
        ap.add_argument(k)
    ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--dump', action='store_true', help='also save oid-keyed out-of-fold scores (LOCAL_ONLY npz)')
    a = ap.parse_args()
    dumps = {}
    t0 = time.time()
    oid, M, L, cols, H, layers = load(a.model, a.occ, a.feats)
    pool, layer, C = json.load(open(a.train_json))['final_cfg']
    li = layers.index(layer)
    Xg = np.hstack([hid(H, pool, li, np.arange(len(oid))), L.astype(np.float32)])
    del H
    z = np.load(a.sc)
    assert [int(x) for x in z['layers']] == layers, (z['layers'], layers)
    pos = {f'{e}:{n}': i for i, (e, n) in enumerate(zip(z['eco'], z['name']))}
    r = np.array([pos[k] for k in M['key']])
    sc_lo = z['sc_logodds'][r].astype(np.float64)
    Xs = np.hstack([z['hid'][r, li].astype(np.float32), sc_lo[:, None].astype(np.float32)])
    blocks = {'P12': Xg, 'SC': Xs}
    cons, _ = consistency(a.model, a.occ, oid, M['key'])
    extra = {'cons': cons, 'xmodel': cross_model(a.model, a.occ, oid, M)}
    pop = popular_set(a.popular)
    allow = np.array([(e, norm(e, n)) in pop for e, n in zip(M['eco'], M['name'])])
    held, lab0 = M['heldout'], M['label']
    cat = np.where(held == 'post_release', 'post_release', np.where(held == 'suspicious_pre', 'suspicious_pre',
          np.where(lab0 == 1, 'madeup', np.where((lab0 == 0) & (M['status'] == 'popular'), 'popular',
          np.where(lab0 == 0, 'established', 'other')))))
    schemes = {'paper': (lab0 == 1, lab0 >= 0),
               'time': ((lab0 == 1) | (cat == 'post_release'),
                        (lab0 >= 0) | (cat == 'post_release') | (cat == 'suspicious_pre'))}
    out = {'model': a.model, 'cfg': [pool, layer, C], 'n': len(oid),
           'counts': {c: int((cat == c).sum()) for c in np.unique(cat)},
           'allowlisted_share': {c: float(allow[cat == c].mean()) for c in np.unique(cat)}, 'results': {}}
    for sch, (ypos, lab) in schemes.items():
        y = ypos.astype(int)
        for sp, groups in (('A', M['grp']), ('B', M['key'])):
            f = folds_of(groups, 5, 0)
            res = Parallel(n_jobs=a.jobs)(delayed(one_fold)(blocks, C, y, lab, groups, extra, f != k, f == k, k)
                                          for k in range(5))
            S = {d: np.zeros(len(y)) for d in ['P12', 'SC', *STACKS]}
            for te, s1, o in res:
                for b, v in s1.items():
                    S[b][te] = v
                for d, v in o.items():
                    S[d][te] = v
            S['SC0'] = -sc_lo
            rr = {}
            for det, s in S.items():
                yl, sl = y[lab], s[lab]
                thr = float(np.quantile(sl[yl == 0], 0.95))
                flag = s >= thr
                d = {'auroc': float(roc_auc_score(yl, sl)), 'tpr_fpr5': tpr_at(yl, sl, .05),
                     'tpr_fpr10': tpr_at(yl, sl, .10),
                     'flag_rate': {c: float(flag[cat == c].mean()) for c in np.unique(cat)}}
                flag10 = s >= float(np.quantile(sl[yl == 0], 0.90))   # same, threshold at 10% FPR on real packages
                d['flag_rate10'] = {c: float(flag10[cat == c].mean()) for c in np.unique(cat)}
                # allowlist: popular-list names are never flagged; 5% FPR over all real-package samples
                sa = np.where(allow, -np.inf, s)
                sal = sa[lab]
                neg = sal[yl == 0]
                thr_a = float(np.quantile(neg, 0.95)) if np.isfinite(np.quantile(neg, 0.95)) else -np.inf
                fa = (sa >= thr_a) & ~allow
                nonpop_neg = lab & (y == 0) & ~allow
                d['allowlist'] = {'tpr_fpr5_overall': float(fa[lab & (y == 1)].mean()),
                                  'fpr_overall': float(fa[lab & (y == 0)].mean()),
                                  'fpr_nonpopular_real': float(fa[nonpop_neg].mean()),
                                  'flag_rate': {c: float(fa[cat == c].mean()) for c in np.unique(cat)}}
                for q in (0.10, 0.20):           # TPR when the FPR on non-popular real packages is capped at q
                    t = np.quantile(s[nonpop_neg], 1 - q)
                    fq = (s >= t) & ~allow
                    d['allowlist'][f'tpr_at_nonpop_fpr{int(q*100)}'] = float(fq[lab & (y == 1)].mean())
                    d['allowlist'][f'post_release_at_nonpop_fpr{int(q*100)}'] = float(fq[cat == 'post_release'].mean())
                rr[det] = d
            out['results'][f'{sch}_{sp}'] = rr
            if a.dump:
                dumps.update({f'{sch}_{sp}_{det}': s.astype(np.float32) for det, s in S.items()})
            print(sch, sp, {k: (round(rr[k]['auroc'], 3), round(rr[k]['tpr_fpr5'], 3), round(rr[k]['tpr_fpr10'], 3),
                                round(rr[k]['flag_rate'].get('post_release', 0), 3),
                                round(rr[k]['allowlist']['tpr_at_nonpop_fpr10'], 3)) for k in ('P12', 'SC', 'P12+SC', 'ALL')},
                  f'{time.time() - t0:.0f}s', flush=True)
    out['seconds'] = time.time() - t0
    json.dump(out, open(os.path.join(a.out, f'improve_all_{short_of(a.model)}.json'), 'w'), indent=1)
    if a.dump:
        np.savez(os.path.join(a.out, f'scores_all_{short_of(a.model)}_LOCAL_ONLY.npz'), oid=oid, **dumps)


if __name__ == '__main__':
    main()
