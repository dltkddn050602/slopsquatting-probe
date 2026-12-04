"""Average improve_all*_*.json over the generating models (macro mean; post-release and non-popular rates pooled).
usage: python summarize_all.py OUT_DIR [OUT_JSON] [PREFIX]   (PREFIX: improve_all (default) or improve_all2)"""
import glob, json, os, sys
import numpy as np

d = sys.argv[1]
pre = sys.argv[3] if len(sys.argv) > 3 else 'improve_all'
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, f'{pre}_*.json')))]
DETS = list(R[0]['results']['paper_B'])
summary = {'n_models': len(R), 'models': [r['model'] for r in R]}


def pooled(rs, key, det, cat, sub=None, fr='flag_rate'):
    num = sum((r['results'][key][det][sub] if sub else r['results'][key][det])[fr].get(cat, 0) * r['counts'].get(cat, 0)
              for r in rs)
    return num / max(1, sum(r['counts'].get(cat, 0) for r in rs))


for key in R[0]['results']:
    summary[key] = {}
    print(f'\n== {key} ({len(R)} models)  AUROC | TPR@FPR5 | TPR@FPR10 | post-release flag | non-popular real flag'
          ' | allowlist: TPR@5% overall (non-pop FPR) | TPR@non-pop FPR10 / 20')
    for det in DETS:
        x = [r['results'][key][det] for r in R]
        s = {'auroc': np.mean([v['auroc'] for v in x]), 'tpr_fpr5': np.mean([v['tpr_fpr5'] for v in x]),
             'tpr_fpr10': np.mean([v['tpr_fpr10'] for v in x]),
             'post_release_flag': pooled(R, key, det, 'post_release'),
             'established_flag': pooled(R, key, det, 'established'),
             'suspicious_pre_flag': pooled(R, key, det, 'suspicious_pre'),
             'popular_flag': pooled(R, key, det, 'popular'),
             **({'post_release_flag10': pooled(R, key, det, 'post_release', fr='flag_rate10'),
                 'established_flag10': pooled(R, key, det, 'established', fr='flag_rate10'),
                 'popular_flag10': pooled(R, key, det, 'popular', fr='flag_rate10')}
                if 'flag_rate10' in x[0] else {}),
             'allow_tpr_fpr5_overall': np.mean([v['allowlist']['tpr_fpr5_overall'] for v in x]),
             'allow_fpr_nonpopular': np.mean([v['allowlist']['fpr_nonpopular_real'] for v in x]),
             'allow_tpr_nonpop_fpr10': np.mean([v['allowlist']['tpr_at_nonpop_fpr10'] for v in x]),
             'allow_tpr_nonpop_fpr20': np.mean([v['allowlist']['tpr_at_nonpop_fpr20'] for v in x]),
             'allow_post_nonpop_fpr20': np.mean([v['allowlist']['post_release_at_nonpop_fpr20'] for v in x]),
             'per_model_tpr_fpr5': {r['model'].split('/')[-1]: round(v['tpr_fpr5'], 3) for r, v in zip(R, x)}}
        summary[key][det] = s
        print(f"{det:16s} {s['auroc']:.3f} | {s['tpr_fpr5']:.3f} | {s['tpr_fpr10']:.3f} | {s['post_release_flag']:.3f}"
              f" | {s['established_flag']:.3f} | {s['allow_tpr_fpr5_overall']:.3f} ({s['allow_fpr_nonpopular']:.3f})"
              f" | {s['allow_tpr_nonpop_fpr10']:.3f} / {s['allow_tpr_nonpop_fpr20']:.3f}")
if len(sys.argv) > 2:
    json.dump(summary, open(sys.argv[2], 'w'), indent=1, default=float)
