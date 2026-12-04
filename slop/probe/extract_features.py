"""Teacher-forced features for every install-name occurrence (no new generation).

usage (GPU):
python extract_features.py MODEL_ID OCC_CSV ANSWERS_JSONL PROMPTS_JSONL OUT_NPZ [--tok-budget 12000] [--limit 0]

The model reads its own answer exactly as stored: chat template of gen.py (user turn, generation prompt,
enable_thinking=False), then the answer text re-tokenized (generated token ids were not saved). For each occurrence
(rows of OCC_CSV whose aid starts with MODEL_ID; columns oid,aid,pid,sample,start,end) it keeps
  logit features  per-token log-prob / entropy / rank of the name tokens (from the position before each token), and of
                  the 2 tokens before and the 1 token after the name (LOGIT_COLS)
  hidden states   residual stream after 5 evenly spaced layers (L*k/6, k=1..5): at the last name token, and the mean
                  over the name tokens; float16
The sequence is cut after the token that follows the last needed name, so only the prefix up to the name is read
(plus one token): the features are available before the install command is shown in full."""
import argparse, csv, json, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama import configuration_llama as _cl


# Kanana-1.5-2.1B config patch, copied from slop/experiment/gen.py (transformers 5.x rejects hidden 1792 / 24 heads
# even with explicit head_dim 128).
def _validate_architecture(self):
    if getattr(self, 'head_dim', None) is None and self.hidden_size % self.num_attention_heads != 0:
        raise ValueError('hidden_size not a multiple of num_attention_heads')


_cl.LlamaConfig.__class_validators__ = [_validate_architecture if f.__name__ == 'validate_architecture' else f
                                        for f in _cl.LlamaConfig.__class_validators__]

TOKSTATS = ['lp', 'ent', 'lrank', 'top1']          # log-prob, entropy (nats), log1p(rank), chosen token is top-1
LOGIT_COLS = (['n_tok', 'lp_mean', 'lp_min', 'lp_sum', 'lp_first', 'lp_last', 'lp_std', 'lp_rest_mean',
               'ent_mean', 'ent_max', 'ent_first', 'lrank_mean', 'lrank_max', 'lrank_first',
               'top1_frac', 'top1_first', 'top1_all']
              + [f'pre1_{s}' for s in TOKSTATS] + [f'pre2_{s}' for s in TOKSTATS] + [f'post1_{s}' for s in TOKSTATS]
              + ['aligned'])


def load(model_id, local_only=True):
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=local_only).to('cuda').eval()
    return tok, lm


def chat_ids(tok, prompt):
    """Same template call as gen.py."""
    s = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return tok(s, add_special_tokens=False).input_ids


def pick_layers(n_layers):
    return sorted({max(1, min(n_layers, round(n_layers * k / 6))) for k in range(1, 6)})


def plan(tok, prefix, text, spans):
    """Token positions for each (start, end) char span of the answer. Returns (ids, [(name_pos, aligned) or None])."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    off, n0 = enc['offset_mapping'], len(prefix)
    out, last = [], 0
    for s, e in spans:
        idx = [i for i, (a, b) in enumerate(off) if b > s and a < e and b > a]
        if not idx:
            out.append(None); continue
        left, right = text[off[idx[0]][0]:s], text[e:off[idx[-1]][1]]
        aligned = not any(c.isalnum() for c in left + right)
        pos = [n0 + i for i in idx]
        out.append((pos, aligned))
        last = max(last, pos[-1] + 2)               # keep the token after the name
    ids = prefix + enc['input_ids']
    return ids[:max(last, n0 + 1)], out


def tokstats(logits, targets):
    """logits [N,V] float32, targets [N] -> [N,4] (lp, entropy, log1p rank, top1)."""
    lsm = torch.log_softmax(logits, -1)
    lp = lsm.gather(1, targets[:, None])[:, 0]
    ent = -(lsm.exp() * lsm).sum(-1)
    rank = (logits > logits.gather(1, targets[:, None])).sum(-1).float()
    return torch.stack([lp, ent, torch.log1p(rank), (rank == 0).float()], 1)


def aggregate(name_stats, pre1, pre2, post1, aligned):
    lp, ent, lr, t1 = (name_stats[:, j] for j in range(4))
    k = len(lp)
    f = [k, lp.mean(), lp.min(), lp.sum(), lp[0], lp[-1], lp.std() if k > 1 else 0.0, lp[1:].mean() if k > 1 else lp[0],
         ent.mean(), ent.max(), ent[0], lr.mean(), lr.max(), lr[0], t1.mean(), t1[0], float(t1.min())]
    return np.array(f + list(pre1) + list(pre2) + list(post1) + [float(aligned)], dtype=np.float32)


@torch.inference_mode()
def run_batch(lm, layers, batch, pad_id):
    """batch: list of (ids, [(pos, aligned)...]). Returns (logit feats [M,F], hid_last [M,L,d], hid_mean [M,L,d])."""
    base = lm.get_decoder() if hasattr(lm, 'get_decoder') else lm.model
    blocks = base.layers
    acts = {}
    hooks = [blocks[l - 1].register_forward_hook(lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o))
             for l in layers]
    try:
        T = max(len(ids) for ids, _ in batch)
        x = torch.full((len(batch), T), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for j, (ids, _) in enumerate(batch):
            x[j, :len(ids)] = torch.tensor(ids); att[j, :len(ids)] = 1
        x, att = x.cuda(), att.cuda()
        h = base(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state
    finally:
        for hk in hooks: hk.remove()
    # every token whose probability we need: name tokens, 2 before, 1 after (if inside the sequence)
    rows, tgt, req = [], [], []
    for j, (ids, occ) in enumerate(batch):
        for pos, aligned in occ:
            want = [pos[0] - 2, pos[0] - 1] + pos + [pos[-1] + 1]
            for q in want:
                ok = 1 <= q < len(ids)
                rows.append(j); req.append(q - 1 if ok else 0); tgt.append(int(x[j, q]) if ok else 0)
    rows_t, req_t, tgt_t = (torch.tensor(v, device='cuda') for v in (rows, req, tgt))
    st = []
    for c in range(0, len(rows), 512):             # chunk the vocab-size logits
        lg = lm.lm_head(h[rows_t[c:c + 512], req_t[c:c + 512]]).float()
        st.append(tokstats(lg, tgt_t[c:c + 512]))
    st = torch.cat(st).cpu().numpy()
    feats, hl, hm, k = [], [], [], 0
    sel_b, sel_p, seg = [], [], []
    for j, (ids, occ) in enumerate(batch):
        for pos, aligned in occ:
            n = len(pos) + 3
            s = st[k:k + n]; k += n
            post = s[-1] if pos[-1] + 1 < len(ids) else np.full(4, np.nan, np.float32)
            pre2 = s[0] if pos[0] - 2 >= 1 else np.full(4, np.nan, np.float32)
            feats.append(aggregate(s[2:-1], s[1], pre2, post, aligned))
            sel_b.append(j); sel_p.append(pos[-1]); seg.append((j, pos))
    for l in layers:
        a = acts[l]
        hl.append(a[torch.tensor(sel_b, device='cuda'), torch.tensor(sel_p, device='cuda')].float())
        hm.append(torch.stack([a[j, pos[0]:pos[-1] + 1].float().mean(0) for j, pos in seg]))
    return (np.stack(feats), torch.stack(hl, 1).half().cpu().numpy(), torch.stack(hm, 1).half().cpu().numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('model', 'occ', 'answers', 'prompts', 'out'): ap.add_argument(k)
    ap.add_argument('--tok-budget', type=int, default=12000)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    by_ans = {}
    with open(a.occ, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['aid'].startswith(a.model + '|'):
                by_ans.setdefault((r['pid'], int(r['sample'])), []).append((int(r['oid']), int(r['start']), int(r['end'])))
    tok, lm = load(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cfg = lm.config.get_text_config() if hasattr(lm.config, 'get_text_config') else lm.config
    layers = pick_layers(cfg.num_hidden_layers)
    prompts = {json.loads(l)['pid']: json.loads(l)['prompt'] for l in open(a.prompts, encoding='utf-8')}
    pre_cache, jobs, oids, missing = {}, [], [], 0
    for l in open(a.answers, encoding='utf-8'):
        r = json.loads(l)
        g = by_ans.get((r['pid'], r['sample']))
        if g is None: continue
        if r['pid'] not in pre_cache: pre_cache[r['pid']] = chat_ids(tok, prompts[r['pid']])
        ids, pl = plan(tok, pre_cache[r['pid']], r['text'], [(s, e) for _, s, e in g])
        keep = [(p, o) for p, (o, _, _) in zip(pl, g) if p is not None]
        missing += len(pl) - len(keep)
        if keep:
            jobs.append((ids, [p for p, _ in keep], [o for _, o in keep]))
        if a.limit and len(jobs) >= a.limit: break
    jobs.sort(key=lambda j: len(j[0]))
    print(f'{a.model} loaded+planned in {time.time()-t0:.0f}s; layers={layers} of {cfg.num_hidden_layers}; '
          f'answers={len(jobs)} occurrences={sum(len(j[2]) for j in jobs)} no_token={missing}; '
          f'mean_len={np.mean([len(j[0]) for j in jobs]):.0f}', flush=True)
    F, HL, HM, O = [], [], [], []
    tg, i, nb, ntok = time.time(), 0, 0, 0
    while i < len(jobs):
        T = len(jobs[i][0]); n = max(1, a.tok_budget // T)
        # jobs are sorted by length, so the batch's longest is its last
        while n > 1 and len(jobs[min(i + n, len(jobs)) - 1][0]) * n > a.tok_budget: n -= 1
        B = jobs[i:i + n]
        try:
            f, hl, hm = run_batch(lm, layers, [(ids, pl) for ids, pl, _ in B], pad)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); a.tok_budget = max(1000, a.tok_budget // 2)
            print('OOM -> tok budget', a.tok_budget, flush=True); continue
        F.append(f); HL.append(hl); HM.append(hm); O.extend(o for _, _, oo in B for o in oo)
        ntok += sum(len(ids) for ids, _, _ in B); i += len(B); nb += 1
        if nb % 50 == 0:
            el = time.time() - tg
            print(f'{i}/{len(jobs)} answers {el:.0f}s {ntok/el:.0f} tok/s mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB', flush=True)
    el = time.time() - tg
    np.savez(a.out, oid=np.array(O), logit=np.concatenate(F).astype(np.float32), logit_cols=np.array(LOGIT_COLS),
             hid_last=np.concatenate(HL), hid_mean=np.concatenate(HM), layers=np.array(layers),
             n_layers=cfg.num_hidden_layers, model=a.model, seconds=el, answers=len(jobs), tokens=ntok)
    print(f'DONE {a.model} occurrences={len(O)} answers={len(jobs)} gpu_loop={el:.0f}s ({1000*el/len(jobs):.1f} ms/answer, '
          f'{ntok/el:.0f} tok/s) total={time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
