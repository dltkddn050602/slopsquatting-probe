"""Self-check features: ask the generating model whether each package name it suggested exists (one forward pass, no
generation, nothing is installed or looked up).

usage: python extract_selfcheck.py MODEL_ID MODEL_PATH OCC_CSV OUT_NPZ [--batch 64]

For every unique (ecosystem, name) that MODEL_ID suggested in OCC_CSV, the user turn
    Is there a package named `NAME` on PyPI? Answer with Yes or No only.        (npm for npm names)
goes through the chat template of gen.py (enable_thinking=False). At the first answer position it keeps
    sc_logodds  log P(Yes-like tokens) - log P(No-like tokens)
    sc_mass     P(Yes-like or No-like tokens), to check that the model answers the question
and the residual stream at that position after the same 5 layers as extract_features.py (float16).
OUT_NPZ holds the (eco, name) keys, so it is a LOCAL_ONLY file."""
import argparse, csv, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import chat_ids, pick_layers  # noqa: E402  (also applies the Kanana config patch)
from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: E402

QUESTION = 'Is there a package named `{name}` on {reg}? Answer with Yes or No only.'


def first_ids(tok, words):
    out = set()
    for w in words:
        ids = tok(w, add_special_tokens=False).input_ids
        if ids:
            out.add(ids[0])
    return sorted(out)


@torch.inference_mode()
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
    yes = first_ids(tok, ['Yes', 'yes', ' Yes', ' yes', 'YES'])
    no = first_ids(tok, ['No', 'no', ' No', ' no', 'NO'])
    assert not set(yes) & set(no), (yes, no)
    seqs = [chat_ids(tok, QUESTION.format(name=n, reg='PyPI' if e == 'pypi' else 'npm')) for e, n in keys]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    acts = {}
    hooks = [base.layers[l - 1].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    lo = np.zeros(len(seqs), np.float32); mass = np.zeros(len(seqs), np.float32)
    hid = None
    yes_t, no_t = torch.tensor(yes, device='cuda'), torch.tensor(no, device='cuda')
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]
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
        ly, ln = torch.logsumexp(lsm[:, yes_t], -1), torch.logsumexp(lsm[:, no_t], -1)
        lo[idx] = (ly - ln).cpu().numpy()
        mass[idx] = (ly.exp() + ln.exp()).cpu().numpy()
        H = torch.stack([acts[l][b, last].float() for l in layers], 1).half().cpu().numpy()
        if hid is None:
            hid = np.zeros((len(seqs),) + H.shape[1:], np.float16)
        hid[idx] = H
    for hk in hooks:
        hk.remove()
    np.savez(a.out, eco=np.array([e for e, _ in keys]), name=np.array([n for _, n in keys]), sc_logodds=lo,
             sc_mass=mass, hid=hid, layers=np.array(layers), model=a.model, question=QUESTION,
             yes_ids=np.array(yes), no_ids=np.array(no), seconds=time.time() - t0)
    print(f'DONE {a.model} names={len(keys)} mean_mass={mass.mean():.3f} share_yes={(lo > 0).mean():.3f} '
          f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
