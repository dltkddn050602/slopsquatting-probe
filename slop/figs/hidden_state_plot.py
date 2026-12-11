"""Do real and made-up names separate in the generating model's hidden state? (results/figures/fig5_*)

Input: one model's feature file from slop/probe/extract_features.py and occ_LOCAL_ONLY.csv. One dot per unique name
(hidden state averaged over its occurrences), real names = label 0, made-up names = label 1.

  fig5_hidden_state_pca.png        PCA of the standardized hidden states, no labels used
  fig5_hidden_state_direction.png  x = direction learned by logistic regression on 70% of the names, y = first PC of
                                   the rest; only the other 30% are drawn. Dashed line = threshold at which 10% of real
                                   names get a warning, set from 5-fold out-of-fold scores of the training names.

Only registered, popular names are labelled in the figures.
Usage: python -I hidden_state_plot.py <feats/<model>_LOCAL_ONLY.npz> <occ_LOCAL_ONLY.csv> <layer> <out dir>
(paper figure: Qwen2.5-Coder-7B-Instruct, layer 19, the layer its final hidden-state probe uses)
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

SHOW = ['pypi:numpy', 'pypi:requests', 'pypi:pandas']
NAVY, RED, GRAY = '#1F3864', '#A00000', '#555555'
C = 0.0005  # L2 strength of the final hidden-state probe
HALO = [pe.withStroke(linewidth=3, foreground='white')]


def load(feats, occ, layer):
    z = np.load(feats)
    li = [int(x) for x in z['layers']].index(layer)
    model = str(z['model'])
    rows = {}
    with open(occ, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['aid'].startswith(model + '|'): rows[int(r['oid'])] = r
    y = np.array([int(rows[o]['label']) for o in z['oid']])
    names = np.array([rows[o]['eco'] + ':' + rows[o]['name'] for o in z['oid']])
    keep = y >= 0
    return z['hid_mean'][:, li, :][keep].astype(np.float32), names[keep], y[keep]


def main(feats, occ, layer, out):
    plt.rcParams.update({'font.family': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 14})
    X, names, y = load(feats, occ, int(layer))
    uniq, inv = np.unique(names, return_inverse=True)
    Xn = np.stack([X[inv == i].mean(0) for i in range(len(uniq))])
    yn = np.array([y[inv == i][0] for i in range(len(uniq))])
    rng = np.random.default_rng(0)
    shown = np.isin(uniq, SHOW)
    sample = np.zeros(len(uniq), bool)
    for c in (0, 1):
        sample[rng.permutation(np.where(yn == c)[0])[:400]] = True

    def draw(P, mask, fname, xlabel, ylabel, boundary=None):
        fig, ax = plt.subplots(figsize=(6.3, 4.8), dpi=300)
        for c, col in ((0, NAVY), (1, RED)):
            m = mask & (yn == c)
            ax.scatter(P[m, 0], P[m, 1], s=14, c=col, alpha=0.45, linewidths=0)
        for i in np.where(shown & mask)[0]:
            col = RED if yn[i] else NAVY
            left = uniq[i] == 'pypi:numpy'
            ax.scatter(*P[i], s=60, c=col, edgecolors='white', linewidths=1.2, zorder=3)
            ax.annotate(uniq[i].split(':', 1)[1], P[i], xytext=(-8, -6) if left else (7, 5), textcoords='offset points',
                        ha='right' if left else 'left', va='top' if left else 'baseline', color=col, fontsize=14,
                        fontweight='bold', family=['Courier New', 'DejaVu Sans Mono'], zorder=4, path_effects=HALO)
        if boundary is not None:
            ax.axvline(boundary, color=GRAY, ls='--', lw=1.2)
            ax.text(boundary, 0.015, ' Warning threshold\n (10% of real names)', color=GRAY, fontsize=11,
                    transform=ax.get_xaxis_transform(), va='bottom', ha='left', path_effects=HALO)
        ax.text(0.02, 0.97, 'Real names', color=NAVY, fontweight='bold', transform=ax.transAxes, va='top', path_effects=HALO)
        ax.text(0.02, 0.90, 'Invented names', color=RED, fontweight='bold', transform=ax.transAxes, va='top',
                path_effects=HALO)
        ax.set_xlabel(xlabel, color=GRAY); ax.set_ylabel(ylabel, color=GRAY)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color('#BFBFBF')
        fig.tight_layout(); fig.savefig(os.path.join(out, fname), facecolor='white'); plt.close(fig)

    os.makedirs(out, exist_ok=True)
    print(f'unique names {len(uniq)}, made up {int(yn.sum())}')
    pca = PCA(2, random_state=0)
    P = pca.fit_transform(StandardScaler().fit_transform(Xn))
    draw(P, sample | shown, 'fig5_hidden_state_pca.png', 'PC1', 'PC2')
    print('PCA: AUROC of PC1 alone', round(roc_auc_score(yn, P[:, 0]), 3))

    test = shown | (rng.random(len(uniq)) < 0.3)
    Zt = StandardScaler().fit(Xn[~test]).transform(Xn)
    clf = LogisticRegression(max_iter=5000, C=C).fit(Zt[~test], yn[~test])
    wn = np.linalg.norm(clf.coef_[0]); w = clf.coef_[0] / wn
    x1 = Zt @ w
    R = Zt - np.outer(x1, w)
    y1 = PCA(1, random_state=0).fit(R[~test]).transform(R)[:, 0]
    oof = cross_val_predict(LogisticRegression(max_iter=5000, C=C), Zt[~test], yn[~test], cv=5,
                            method='decision_function')
    b = (float(np.quantile(oof[yn[~test] == 0], 0.90)) - clf.intercept_[0]) / wn
    draw(np.c_[x1, y1], test & (sample | shown), 'fig5_hidden_state_direction.png',
         'Direction learned by logistic regression  →', '', boundary=b)
    t = test & ~shown
    print(f'held-out names {int(t.sum())}: AUROC {roc_auc_score(yn[t], x1[t]):.3f}, '
          f'warned real {(x1[t & (yn == 0)] > b).mean():.3f}, warned made-up {(x1[t & (yn == 1)] > b).mean():.3f}')


if __name__ == '__main__':
    main(*sys.argv[1:5])
