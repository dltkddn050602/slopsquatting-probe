"""Train and cross-validate the made-up-name detectors for one model (numpy + scikit-learn only).

usage: python train_probe.py MODEL_ID OCC_CSV FEATS_NPZ OUT_DIR [--jobs 8] [--folds 5]

Detectors (score: higher = more likely made up)
  B1  training-free: minus the mean log-prob of the name tokens
  B2  name only (black box): char 2-5-gram TF-IDF of the name + ecosystem, logistic regression
  P1  logit features (name tokens, 2 tokens before, 1 after; LOGIT_COLS of extract_features.py), standardized LR
  P2  hidden-state probe: standardized LR on one layer / pooling, chosen on an inner validation split
  P12 P2 + logit features (white box, no name string; this is the deployable one)
  P3  P2 + logit features + the B2 score (B2 cross-fitted inside the training part)
Splits (labeled occurrences only; 5 group folds)
  A  by task (Korea-specific tasks: the Python and JavaScript versions share a group; EN and KO prompts of a task too)
  B  by name string: test names never occur in training
Then: final models on all labeled occurrences, threshold = 95th percentile of split-B out-of-fold scores of real
names (5% FPR), applied to the held-out occurrences; and transfer EN->KO, KO->EN (task-disjoint) and general->Korea.
Outputs: OUT_DIR/scores_<model>_LOCAL_ONLY.npz (oid-keyed scores), train_<model>.json (configs, layer table, timings),
detector_<model>.npz (final P1/P2/P12 weights + thresholds, no names)."""
import argparse, csv, json, os, time
import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DETS = ['B1', 'B2', 'P1', 'P2', 'P12', 'P3']
C_HID = (0.0005, 0.002, 0.02)   # LR strengths tried for hidden states (standardized, d = 1.5k-4k)


def short_of(model_id):
    return model_id.split('/')[-1]


def load(model_id, occ_csv, npz):
    z = np.load(npz)
    oid = z['oid']
    rows = {}
    with open(occ_csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['aid'].startswith(model_id + '|'): rows[int(r['oid'])] = r
    M = {k: np.array([rows[o][k] for o in oid]) for k in ('grp', 'tid', 'eco', 'name', 'plang', 'group', 'heldout', 'status')}
    M['label'] = np.array([int(rows[o]['label']) for o in oid])
    M['key'] = np.char.add(np.char.add(M['eco'], ':'), M['name'])
    cols = [str(c) for c in z['logit_cols']]
    L = z['logit'].astype(np.float64)
    miss = np.isnan(L[:, [cols.index('pre2_lp'), cols.index('post1_lp')]]).astype(np.float64)
    L = np.hstack([np.nan_to_num(L), miss])
    cols = cols + ['pre2_missing', 'post1_missing']
    H = {'last': z['hid_last'], 'mean': z['hid_mean']}
    return oid, M, L, cols, H, [int(x) for x in z['layers']]


def folds_of(groups, k, seed):
    u = np.unique(groups)
    f = np.random.default_rng(seed).permutation(len(u)) % k
    return f[np.searchsorted(u, groups)]


def std_fit(X):
    mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0
    return mu, sd


def lr_fit(X, y, C):
    mu, sd = std_fit(X)
    m = LogisticRegression(C=C, max_iter=1000, tol=1e-4)
    m.fit((X - mu) / sd, y)
    return mu, sd, m.coef_[0], m.intercept_[0]


def lr_score(P, X):
    mu, sd, w, b = P
    return ((X - mu) / sd) @ w + b


def hid(H, pool, li, idx):
    return H[pool][idx, li].astype(np.float32)


class NameModel:
    def __init__(self, C=2.0):
        self.v = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2, sublinear_tf=True, dtype=np.float32)
        self.C = C

    def _x(self, eco, name, fit=False):
        t = np.char.add(np.char.add('^', name), '$')
        X = self.v.fit_transform(t) if fit else self.v.transform(t)
        return hstack([X, csr_matrix((eco == 'npm').astype(np.float32)[:, None])]).tocsr()

    def fit(self, eco, name, y):
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(self._x(eco, name, True), y)
        return self

    def score(self, eco, name):
        return self.m.decision_function(self._x(eco, name))


def inner_split(groups, seed, frac=0.2):
    u = np.unique(groups)
    val = set(np.random.default_rng(seed).choice(u, max(1, int(frac * len(u))), replace=False))
    return np.array([g not in val for g in groups])


def b2_crossfit(M, tr, groups, seed, k=3):
    """B2 scores for the training rows from k inner folds (so P3 never sees in-sample B2 scores)."""
    out = np.zeros(len(tr))
    f = folds_of(groups[tr], k, seed)
    for j in range(k):
        a, b = tr[f != j], tr[f == j]
        out[f == j] = NameModel().fit(M['eco'][a], M['name'][a], M['label'][a]).score(M['eco'][b], M['name'][b])
    return out


def select_cfg(H, layers, M, tr, groups, seed):
    """Pick (pool, layer index, C) by AUROC on an inner validation split of the training rows."""
    keep = inner_split(groups[tr], seed)
    a, b = tr[keep], tr[~keep]
    ya, yb = M['label'][a], M['label'][b]
    res = {}
    for pool in ('last', 'mean'):
        for li in range(len(layers)):
            Xa, Xb = hid(H, pool, li, a), hid(H, pool, li, b)
            for C in C_HID:
                res[(pool, li, C)] = roc_auc_score(yb, lr_score(lr_fit(Xa, ya, C), Xb))
    return max(res, key=res.get), res


def fit_all(H, layers, M, L, tr, te, groups, seed, cfg=None):
    """Fit every detector on rows tr, score rows te. cfg=None -> choose the hidden-state config on inner validation."""
    y = M['label'][tr]
    table = None
    if cfg is None:
        cfg, table = select_cfg(H, layers, M, tr, groups, seed)
    pool, li, C = cfg
    s = {'B1': -L[te, 1]}
    nm = NameModel().fit(M['eco'][tr], M['name'][tr], y)
    s['B2'] = nm.score(M['eco'][te], M['name'][te])
    s['P1'] = lr_score(lr_fit(L[tr], y, 1.0), L[te])
    Htr, Hte = hid(H, pool, li, tr), hid(H, pool, li, te)
    s['P2'] = lr_score(lr_fit(Htr, y, C), Hte)
    s['P12'] = lr_score(lr_fit(np.hstack([Htr, L[tr]]), y, C), np.hstack([Hte, L[te]]))
    b2tr = b2_crossfit(M, tr, groups, seed)
    s['P3'] = lr_score(lr_fit(np.hstack([Htr, L[tr], b2tr[:, None]]), y, C), np.hstack([Hte, L[te], s['B2'][:, None]]))
    return s, cfg, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('model', 'occ', 'feats', 'out'): ap.add_argument(k)
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sm = short_of(a.model)
    oid, M, L, cols, H, layers = load(a.model, a.occ, a.feats)
    lab = np.where(M['label'] >= 0)[0]
    N = len(oid)
    print(f'{sm}: occurrences {N}, labeled {len(lab)} (made up {int((M["label"] == 1).sum())}), '
          f'held out {dict(zip(*np.unique(M["heldout"][M["label"] < 0], return_counts=True)))}; d={H["last"].shape[2]} layers={layers}',
          flush=True)
    out = {'oid': oid}
    info = {'model': a.model, 'layers': layers, 'logit_cols': cols, 'n': N, 'n_labeled': int(len(lab)), 'C_hid': C_HID}
    splits = {'A': M['grp'], 'B': M['key']}
    for sp, groups in splits.items():
        fold = np.full(N, -1)
        fold[lab] = folds_of(groups[lab], a.folds, a.seed)
        jobs = [(lab[fold[lab] != k], lab[fold[lab] == k]) for k in range(a.folds)]
        res = Parallel(n_jobs=a.jobs)(delayed(fit_all)(H, layers, M, L, tr, te, groups, a.seed + k)
                                      for k, (tr, te) in enumerate(jobs))
        for d in DETS:
            v = np.full(N, np.nan)
            for (tr, te), (s, _, _) in zip(jobs, res): v[te] = s[d]
            out[f'{sp}_{d}'] = v
        out[f'{sp}_fold'] = fold
        info[f'{sp}_cfg'] = [list(c) for _, c, _ in res]
        info[f'{sp}_layer_table'] = [{f'{p}|{layers[li]}|{C}': round(v, 4) for (p, li, C), v in t.items()} for _, _, t in res]
        aucs = {d: round(roc_auc_score(M['label'][lab], out[f'{sp}_{d}'][lab]), 4) for d in DETS}
        print(f'  split {sp}: pooled OOF AUROC {aucs}  cfgs {info[f"{sp}_cfg"]}  {time.time()-t0:.0f}s', flush=True)
        info[f'{sp}_auroc_pooled'] = aucs
    # final models on all labeled rows; hidden config = most common choice over split-B folds
    cfgs = [tuple(c) for c in info['B_cfg']]
    cfg = max(set(cfgs), key=cfgs.count)
    pool, li, C = cfg
    allr = np.arange(N)
    s, _, _ = fit_all(H, layers, M, L, lab, allr, M['key'], a.seed, cfg)
    for d in DETS: out[f'final_{d}'] = s[d]
    real = lab[M['label'][lab] == 0]
    thr = {d: float(np.quantile(out[f'B_{d}'][real], 0.95)) for d in DETS}
    info['final_cfg'] = [pool, layers[li], C]; info['thr_5fpr_from_B_oof'] = thr
    # weights for flag_names (no name strings inside)
    y = M['label'][lab]
    P1 = lr_fit(L[lab], y, 1.0)
    P2 = lr_fit(hid(H, pool, li, lab), y, C)
    P12 = lr_fit(np.hstack([hid(H, pool, li, lab), L[lab]]), y, C)
    np.savez(os.path.join(a.out, f'detector_{sm}.npz'), model=a.model, pool=pool, layer=layers[li], layer_index=li, C=C,
             logit_cols=np.array(cols), **{f'{n}_{k}': v for n, P in (('P1', P1), ('P2', P2), ('P12', P12))
                                          for k, v in zip(('mu', 'sd', 'w', 'b'), P)},
             **{f'thr_{d}': thr[d] for d in DETS})
    # transfer: prompt language (task-disjoint folds) and task locality
    fA = out['A_fold']
    tasks = []
    for src, dst in (('en', 'ko'), ('ko', 'en')):
        for k in range(a.folds):
            tr = lab[(fA[lab] != k) & (M['plang'][lab] == src)]
            te = lab[(fA[lab] == k) & (M['plang'][lab] == dst)]
            tasks.append((f'lang_{src}2{dst}', tr, te))
    tasks.append(('gen2kor', lab[M['group'][lab] == 'general'], lab[M['group'][lab] == 'korea']))
    res = Parallel(n_jobs=a.jobs)(delayed(fit_all)(H, layers, M, L, tr, te, M['grp'], a.seed, cfg) for _, tr, te in tasks)
    for name in ('lang_en2ko', 'lang_ko2en', 'gen2kor'):
        for d in DETS:
            v = np.full(N, np.nan)
            for (nm, tr, te), (s, _, _) in zip(tasks, res):
                if nm == name: v[te] = s[d]
            out[f'{name}_{d}'] = v
    info['seconds'] = round(time.time() - t0, 1)
    np.savez(os.path.join(a.out, f'scores_{sm}_LOCAL_ONLY.npz'), **out)
    json.dump(info, open(os.path.join(a.out, f'train_{sm}.json'), 'w'), indent=1)
    print(f'DONE {sm} final cfg {info["final_cfg"]} thr {thr} {info["seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
