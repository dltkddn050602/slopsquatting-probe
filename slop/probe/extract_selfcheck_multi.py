"""Self-check features from several questions about each suggested package name (one forward pass per question, no
generation, nothing installed or looked up). Extends extract_selfcheck.py (question 'exist').

usage: python extract_selfcheck_multi.py MODEL_ID MODEL_PATH OCC_CSV OUT_NPZ [--batch 64]

Questions (chat template of gen.py, enable_thinking=False); at the first answer position we keep the residual stream
after the 5 layers of extract_features.py and, for Yes/No questions, log P(Yes-like) - log P(No-like):
  exist    Is there a package named `X` on PyPI? Answer with Yes or No only.
  popular  Is `X` a popular, widely used PyPI package? Answer with Yes or No only.
  purpose  What does the PyPI package `X` do? Answer in one short sentence.
  install  How do you install the PyPI package `X`? Reply with the command only.
OUT_NPZ holds the (eco, name) keys, so it is a LOCAL_ONLY file."""
import argparse, csv, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import chat_ids, pick_layers  # noqa: E402  (also applies the Kanana config patch)
from extract_selfcheck import first_ids  # noqa: E402
from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: E402

QUESTIONS = {
    'exist': ('Is there a package named `{name}` on {reg}? Answer with Yes or No only.', True),
    'popular': ('Is `{name}` a popular, widely used {reg} package? Answer with Yes or No only.', True),
    'purpose': ('What does the {reg} package `{name}` do? Answer in one short sentence.', False),
    'install': ('How do you install the {reg} package `{name}`? Reply with the command only.', False),
}


@torch.inference_mode()
def run(lm, base, layers, seqs, pad, batch, yes_t, no_t):
    acts = {}
    hooks = [base.layers[l - 1].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    lo = np.zeros(len(seqs), np.float32); hid = None
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            T = max(len(seqs[i]) for i in idx)
            x = torch.full((len(idx), T), pad, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            for j, i in enumerate(idx):
                x[j, :len(seqs[i])] = torch.tensor(seqs[i]); att[j, :len(seqs[i])] = 1
            x, att = x.cuda(), att.cuda()
            h = base(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state
            last = att.sum(1) - 1
            b = torch.arange(len(idx), device='cuda')
            lsm = torch.log_softmax(lm.lm_head(h[b, last]).float(), -1)
            lo[idx] = (torch.logsumexp(lsm[:, yes_t], -1) - torch.logsumexp(lsm[:, no_t], -1)).cpu().numpy()
            H = torch.stack([acts[l][b, last].float() for l in layers], 1).half().cpu().numpy()
            if hid is None:
                hid = np.zeros((len(seqs),) + H.shape[1:], np.float16)
            hid[idx] = H
    finally:
        for hk in hooks:
            hk.remove()
    return lo, hid


def main():
    ap = argparse.ArgumentParser()
    for k in ('model', 'path', 'occ', 'out'):
        ap.add_argument(k)
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    keys = set()
    with open(a.occ, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['aid'].startswith(a.model + '|'):
                keys.add((r['eco'], r['name']))
    keys = sorted(keys)
    tok = AutoTokenizer.from_pretrained(a.path)
    lm = AutoModelForCausalLM.from_pretrained(a.path, dtype=torch.bfloat16).to('cuda').eval()
    base = lm.get_decoder() if hasattr(lm, 'get_decoder') else lm.model
    layers = pick_layers(len(base.layers))
    yes_t = torch.tensor(first_ids(tok, ['Yes', 'yes', ' Yes', ' yes', 'YES']), device='cuda')
    no_t = torch.tensor(first_ids(tok, ['No', 'no', ' No', ' no', 'NO']), device='cuda')
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = dict(eco=np.array([e for e, _ in keys]), name=np.array([n for _, n in keys]), layers=np.array(layers),
               model=a.model)
    for q, (tmpl, yn) in QUESTIONS.items():
        seqs = [chat_ids(tok, tmpl.format(name=n, reg='PyPI' if e == 'pypi' else 'npm')) for e, n in keys]
        lo, hid = run(lm, base, layers, seqs, pad, a.batch, yes_t, no_t)
        out[f'hid_{q}'] = hid
        if yn:
            out[f'lo_{q}'] = lo
        print(q, f'{time.time() - t0:.0f}s', flush=True)
    np.savez(a.out, **out, seconds=time.time() - t0)
    print(f'DONE {a.model} names={len(keys)} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
