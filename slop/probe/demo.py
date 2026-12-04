"""Demo of layer 0: show stored answers with the names the probe flags, and time flag_names.

usage (GPU server): python demo.py MODEL_ID DETECTOR_NPZ ANSWERS_JSONL PROMPTS_JSONL OCC_CSV --aid AID [--aid AID ...]
                    [--timing 200] [--json OUT_JSON]
Only registered or placeholder names are printed: any name whose registry status is "not found / no files"
(OCC_CSV status H_*) is replaced by "[unregistered name]", so the output is shareable.
--timing N: time flag_names on N random answers of this model (batch 1, after warm-up) and report ms per answer."""
import argparse, csv, json, os, random, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import load  # noqa: E402
from flag import load_detector, timed_flag_names  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ('model', 'detector', 'answers', 'prompts', 'occ'): ap.add_argument(k)
    ap.add_argument('--aid', action='append', default=[]); ap.add_argument('--timing', type=int, default=0)
    ap.add_argument('--json')
    a = ap.parse_args()
    status = {}
    with open(a.occ, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            status[(r['eco'], r['name'])] = r['status']
    prompts = {json.loads(l)['pid']: json.loads(l)['prompt'] for l in open(a.prompts, encoding='utf-8')}
    answers = {}
    for l in open(a.answers, encoding='utf-8'):
        r = json.loads(l); answers[f"{r['model']}|{r['pid']}|{r['sample']}"] = r
    t0 = time.time()
    tok, lm = load(a.model)
    print(f'loaded {a.model} in {time.time()-t0:.0f}s')
    det = load_detector(a.detector)
    print(f"detector P12: {det['pool']} pooling, layer {det['layer']}, threshold {det['thr_P12']:.3f}")
    out = {'model': a.model, 'examples': []}
    from occurrences import norm
    for aid in a.aid:
        r = answers[aid]
        res, dt = timed_flag_names(lm, tok, prompts[r['pid']], r['text'], det)
        text = r['text']
        shown = []
        for x in sorted(res, key=lambda x: -x['start']):
            st = status.get((x['eco'], norm(x['eco'], x['name'])), 'H_unknown')
            label = '[unregistered name]' if st.startswith('H_') else x['name']
            mark = f'<<{label} | {x["verdict"]} p={x["prob"]:.2f}>>'
            text = text[:x['start']] + mark + text[x['end']:]
            shown.append(dict(eco=x['eco'], name=label, registry_status_2026_11_30=st, verdict=x['verdict'],
                              prob=round(x['prob'], 3), score=round(x['score'], 3), mean_logprob=round(x['lp_mean'], 3)))
        if any(s['name'] == '[unregistered name]' for s in shown):
            text = '(answer text withheld: it contains an unregistered name)'
        print('=' * 80); print('PROMPT:', prompts[r['pid']]); print('-' * 80)
        print(text[:1200]); print('-' * 80)
        for s in reversed(shown): print(s)
        print(f'flag_names: {1000*dt:.1f} ms')
        out['examples'].append(dict(pid=r['pid'], prompt=prompts[r['pid']], answer_marked=text, names=list(reversed(shown)),
                                    ms=round(1000 * dt, 1)))
    if a.timing:
        keys = random.Random(0).sample(sorted(k for k in answers if k.startswith(a.model + '|')), a.timing + 10)
        ts, nn = [], 0
        for i, k in enumerate(keys):
            r = answers[k]
            res, dt = timed_flag_names(lm, tok, prompts[r['pid']], r['text'], det)
            if i >= 10: ts.append(dt); nn += len(res)
        ts = np.array(ts) * 1000
        out['timing'] = dict(answers=len(ts), names=nn, ms_mean=float(ts.mean()), ms_median=float(np.median(ts)),
                             ms_p95=float(np.percentile(ts, 95)), gpu=torch.cuda.get_device_name())
        print('timing', out['timing'])
    if a.json: json.dump(out, open(a.json, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
