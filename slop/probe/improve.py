"""Probe follow-ups for the 12-01 feedback (CPU only; features from extract_features.py, configs from train_probe.py).

usage: python improve.py MODEL_ID OCC_CSV FEATS_NPZ TRAIN_JSON OUT_DIR [--jobs 5]

Label schemes
  paper  1 = not found / no files, 0 = popular or established and first released before the model (as in train_probe.py);
         names registered after the model's release and suspicious pre-release names are scored but not trained on
  time   1 = did not exist when the model was released (not found, no files, OR first registered after the release),
         0 = existed before the release (popular, established, suspicious); answers "what do we do with names the model
         made up that someone registered later": they are made-up names and are trained and tested as such
Detectors
  P12       hidden state (train_probe.py's final layer / pooling / C) + logit features, standardized logistic regression
  P12+cons  stacked: P12 score + sample consistency (share of the model's other samples for the same prompt, and for
            the same task in the other prompt language, that suggest the same name); stage 2 is fit on inner
            out-of-fold P12 scores, so no test fold leaks into either stage
  P12+xmodel        stacked: P12 score + share of the other 12 generating models that suggest the same name for the
                    same task (needs answers from other local models at deployment time)
  P12+cons+xmodel   both
Also a P12 learning curve (25% / 50% / 100% of the training names, split B, paper labels).
Splits: A by task group, B by name (5 folds, same fold assignment as train_probe.py). All rows (labelled or not) are
scored by the model of their fold. Threshold = 95th percentile of the scheme's negatives (FPR 5%).
Output: OUT_DIR/improve_<model>.json (aggregates only, no names)."""
import argparse, csv, json, os, sys, time
from collections import defaultdict
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_probe import load, folds_of, lr_fit, lr_score, hid, short_of  # noqa: E402


def consistency(model_id, occ_csv, oid, key):
    pid, samp = {}, {}
    with open(occ_csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['aid'].startswith(model_id + '|'):
                pid[int(r['oid'])], samp[int(r['oid'])] = r['pid'], int(r['sample'])
    P = np.array([pid[o] for o in oid]); S = np.array([samp[o] for o in oid])
    n = S.max() + 1
    seen = defaultdict(set)
    for p, s, k in zip(P, S, key):
        seen[(p, k)].add(s)
    other = np.array([p[:-2] + ('ko' if p.endswith('en') else 'en') for p in P])
    same = np.array([(len(seen[(p, k)]) - 1) / (n - 1) for p, k in zip(P, key)])
    cross = np.array([len(seen[(q, k)]) / n for q, k in zip(other, key)])
    return np.column_stack([same, cross]), int(n)


def cross_model(model_id, occ_csv, oid, M):
    """Share of the other generating models that suggest the same name for the same task (any sample, any language)."""
    by = defaultdict(set)
    models = set()
    with open(occ_csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            m = r['aid'].split('|')[0]
            models.add(m)
            by[(r['tid'], r['eco'] + ':' + r['name'])].add(m)
    k = len(models) - 1
    return np.array([len(by[(t, key)] - {model_id}) / k for t, key in zip(M['tid'], M['key'])])[:, None]


def tpr_at(y, s, a):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= a].max())


def one_fold(X, C, y, lab, groups, extras, tr_all, te_all, seed):
    tr = tr_all & lab
    P = lr_fit(X[tr], y[tr], C)
    s_te = lr_score(P, X[te_all])
    # inner out-of-fold P12 scores on the training rows for stage 2
    idx = np.where(tr)[0]
    g = folds_of(groups[idx], 3, seed + 1)
    inner = np.zeros(len(idx))
    for k in range(3):
        a, b = idx[g != k], idx[g == k]
        inner[g == k] = lr_score(lr_fit(X[a], y[a], C), X[b])
    out = {}
    for name, E in extras.items():
        st2 = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([inner, E[idx]]), y[idx])
        out[name] = (st2.decision_function(np.column_stack([s_te, E[te_all]])), st2.coef_[0].round(3).tolist())
    return te_all, s_te, out


def lc_fold(X, C, y, lab, groups, frac, tr_all, te_all, seed):
    """Learning curve: train P12 on a random share of the training groups."""
    tr = tr_all & lab
    u = np.unique(groups[tr])
    keep = np.random.default_rng(seed).permutation(len(u))[:max(1, int(frac * len(u)))]
    tr = tr & np.isin(groups, u[keep])
    return te_all, lr_score(lr_fit(X[tr], y[tr], C), X[te_all])


def main():
    ap = argparse.ArgumentParser()
    for k in ('model', 'occ', 'feats', 'train_json', 'out'):
        ap.add_argument(k)
    ap.add_argument('--jobs', type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    oid, M, L, cols, H, layers = load(a.model, a.occ, a.feats)
    pool, layer, C = json.load(open(a.train_json))['final_cfg']
    li = layers.index(layer)
    X = np.hstack([hid(H, pool, li, np.arange(len(oid))), L.astype(np.float32)])
    del H
    cons, n_samples = consistency(a.model, a.occ, oid, M['key'])
    xm = cross_model(a.model, a.occ, oid, M)
    extras = {'P12+cons': cons, 'P12+xmodel': xm, 'P12+cons+xmodel': np.hstack([cons, xm])}
    held, lab0 = M['heldout'], M['label']
    cat = np.where(held == 'post_release', 'post_release', np.where(held == 'suspicious_pre', 'suspicious_pre',
          np.where(lab0 == 1, 'madeup', np.where((lab0 == 0) & (M['status'] == 'popular'), 'popular',
          np.where(lab0 == 0, 'established', 'other')))))
    schemes = {'paper': (lab0 == 1, lab0 >= 0),
               'time': ((lab0 == 1) | (cat == 'post_release'),
                        (lab0 >= 0) | (cat == 'post_release') | (cat == 'suspicious_pre'))}
    out = {'model': a.model, 'cfg': [pool, layer, C], 'n_samples_per_prompt': n_samples, 'n': len(oid),
           'counts': {c: int((cat == c).sum()) for c in np.unique(cat)}, 'results': {}}
    for sch, (ypos, lab) in schemes.items():
        y = ypos.astype(int)
        for sp, groups in (('A', M['grp']), ('B', M['key'])):
            f = folds_of(groups, 5, 0)
            res = Parallel(n_jobs=a.jobs)(delayed(one_fold)(X, C, y, lab, groups, extras, f != k, f == k, k)
                                          for k in range(5))
            S = {d: np.zeros(len(y)) for d in ['P12', *extras]}
            coefs = {d: [] for d in extras}
            for te, s1, o in res:
                S['P12'][te] = s1
                for d, (s2, c) in o.items():
                    S[d][te] = s2
                    coefs[d].append(c)
            r = {'stage2_coef_mean': {d: np.mean(c, 0).round(3).tolist() for d, c in coefs.items()}}
            for det, s in S.items():
                yl, sl = y[lab], s[lab]
                thr = float(np.quantile(sl[yl == 0], 0.95))
                flag = s >= thr
                r[det] = {'auroc': float(roc_auc_score(yl, sl)), 'tpr_fpr5': tpr_at(yl, sl, .05),
                          'tpr_fpr10': tpr_at(yl, sl, .10),
                          'flag_rate': {c: float(flag[cat == c].mean()) for c in np.unique(cat)}}
            if sch == 'paper' and sp == 'B':
                lc = {}
                for frac in (0.25, 0.5):
                    s = np.zeros(len(y))
                    for te, sc in Parallel(n_jobs=a.jobs)(delayed(lc_fold)(X, C, y, lab, groups, frac, f != k, f == k, k)
                                                          for k in range(5)):
                        s[te] = sc
                    lc[str(frac)] = {'auroc': float(roc_auc_score(y[lab], s[lab])), 'tpr_fpr5': tpr_at(y[lab], s[lab], .05)}
                lc['1.0'] = {'auroc': r['P12']['auroc'], 'tpr_fpr5': r['P12']['tpr_fpr5']}
                r['learning_curve_P12'] = lc
            out['results'][f'{sch}_{sp}'] = r
            print(sch, sp, {d: (round(r[d]['auroc'], 3), round(r[d]['tpr_fpr5'], 3), round(r[d]['tpr_fpr10'], 3),
                                round(r[d]['flag_rate'].get('post_release', 0), 3)) for d in S},
                  r.get('learning_curve_P12', ''), f'{time.time()-t0:.0f}s', flush=True)
    out['seconds'] = time.time() - t0
    json.dump(out, open(os.path.join(a.out, f'improve_{short_of(a.model)}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
