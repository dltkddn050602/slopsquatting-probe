"""Ablation table: which signals the detector needs (13-model mean, split B = test names never seen in training).

Rows from train_probe.py (layer / pooling / C re-selected inside every fold):
  B1   mean token log-prob of the name, no training
  P1   probe on the 32 token-probability features only          ("while writing, output only")
  P2   probe on the hidden state only
  P12  hidden state + token-probability features               (hidden-state probe)
Rows from improve_all.py (fixed P12 configuration, via summarize_all.py):
  SC0  log P(Yes) - log P(No) of the self-check question, no training  ("self-check, output only")
  SC   self-check probe (hidden state + Yes/No margin)
  P12  hidden-state probe
  P12+SC  final detector

Detection rate = share of made-up names flagged when 5% / 10% of real packages are flagged (ROC, per model, then
averaged). Usage:
  python -I ablation.py <train_probe out dir> <occ_LOCAL_ONLY.csv> <summary.json> <ablation.json>
"""
import csv, glob, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def tpr_at(y, s, a):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= a].max())


def main(scores_dir, occ_csv, summary_json, out_json):
    label = {}
    with open(occ_csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            label[int(r['oid'])] = int(r['label'])
    per_model = {}
    for p in sorted(glob.glob(os.path.join(scores_dir, 'scores_*_LOCAL_ONLY.npz'))):
        model = os.path.basename(p)[len('scores_'):-len('_LOCAL_ONLY.npz')]
        z = np.load(p)
        y = np.array([label[int(o)] for o in z['oid']])
        per_model[model] = {}
        for det in ('B1', 'P1', 'P2', 'P12'):
            s = z[f'B_{det}']
            m = (y >= 0) & np.isfinite(s)
            per_model[model][det] = {'auroc': float(roc_auc_score(y[m], s[m])),
                                     'tpr_fpr10': tpr_at(y[m], s[m], .10), 'tpr_fpr5': tpr_at(y[m], s[m], .05)}
    keys = ('auroc', 'tpr_fpr10', 'tpr_fpr5')
    nested = {det: {k: float(np.mean([per_model[m][det][k] for m in per_model])) for k in keys}
              for det in ('B1', 'P1', 'P2', 'P12')}
    summ = json.load(open(summary_json))['paper_B']
    fixed = {det: {k: summ[det][k] for k in keys} for det in ('SC0', 'SC', 'P12', 'P12+SC')}
    out = {'split': 'B (test names never seen in training)', 'n_models': len(per_model),
           'train_probe_nested': nested, 'improve_all_fixed': fixed, 'per_model_nested': per_model}
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    print('| detector | source | AUROC | detection @10% | detection @5% |\n|---|---|---|---|---|')
    for src, d in (('train_probe', nested), ('improve_all', fixed)):
        for det, v in d.items():
            print(f"| {det} | {src} | {v['auroc']:.3f} | {100 * v['tpr_fpr10']:.1f}% | {100 * v['tpr_fpr5']:.1f}% |")


if __name__ == '__main__':
    main(*sys.argv[1:5])
