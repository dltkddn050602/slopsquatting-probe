"""Batched sampling with HF transformers (no vLLM). usage:
gen.py PROMPTS OUT_JSONL MODEL_ID [--n 10 --sample-offset 0 --seed 42 --max-new 384 --temp 0.7 --top-p 0.95
                                   --kv-gb auto --max-seqs 320 --minutes 600 --limit 0]
- n samples per prompt via num_return_sequences; sample ids are offset..offset+n-1, so a later pass with
  --sample-offset 5 --seed 43 tops a 5-sample run up to 10.
- Same decoding for every model: temperature/top-p only (top_k and repetition penalty disabled).
- Each model's own chat template; enable_thinking=False is passed (EXAONE 4.0 hybrid reasoning off; ignored elsewhere).
- Prompts run in a fixed random order so a time cut still leaves a balanced subset; resumable per (pid, sample)."""
import argparse, json, os, random, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, set_seed
from transformers.models.llama import configuration_llama as _cl


# transformers 5.x rejects Llama configs whose hidden_size is not a multiple of the head count even when head_dim is
# given explicitly (Kanana-1.5-2.1B: hidden 1792, 24 heads, head_dim 128). The Llama code uses config.head_dim, so
# only enforce the check when head_dim is absent.
def _validate_architecture(self):
    if getattr(self, 'head_dim', None) is None and self.hidden_size % self.num_attention_heads != 0:
        raise ValueError('hidden_size not a multiple of num_attention_heads')


_cl.LlamaConfig.__class_validators__ = [_validate_architecture if f.__name__ == 'validate_architecture' else f
                                        for f in _cl.LlamaConfig.__class_validators__]
ap = argparse.ArgumentParser()
ap.add_argument('prompts'); ap.add_argument('out'); ap.add_argument('model')
ap.add_argument('--n', type=int, default=10); ap.add_argument('--sample-offset', type=int, default=0)
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--max-new', type=int, default=384)
ap.add_argument('--temp', type=float, default=0.7); ap.add_argument('--top-p', type=float, default=0.95)
ap.add_argument('--kv-gb', default='auto'); ap.add_argument('--reserve-gb', type=float, default=4.5)
ap.add_argument('--max-seqs', type=int, default=320); ap.add_argument('--minutes', type=float, default=600)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
t0 = time.time()
P = [json.loads(l) for l in open(a.prompts, encoding='utf-8')]
random.Random(0).shuffle(P)
if a.limit: P = P[:a.limit]
want = set(range(a.sample_offset, a.sample_offset + a.n))
done = {}
if os.path.exists(a.out):
    for l in open(a.out, encoding='utf-8'):
        r = json.loads(l); done.setdefault(r['pid'], set()).add(r['sample'])
P = [p for p in P if not want <= done.get(p['pid'], set())]

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
cfg = AutoConfig.from_pretrained(a.model)
tc = getattr(cfg, 'text_config', None) or cfg
kvh = getattr(tc, 'num_key_value_heads', None) or tc.num_attention_heads
hd = getattr(tc, 'head_dim', None) or tc.hidden_size // tc.num_attention_heads
nl = tc.num_hidden_layers
kv_tok = 2 * nl * kvh * hd * 2
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to('cuda').eval()
wgb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
free = torch.cuda.mem_get_info()[0] / 1e9
kv_gb = max(1.0, free - a.reserve_gb) if a.kv_gb == 'auto' else float(a.kv_gb)
seqs = int(min(a.max_seqs, kv_gb * 1e9 / (kv_tok * (a.max_new + 260))))
bp = max(1, seqs // a.n)
gc = model.generation_config
print(f'{a.model} loaded in {time.time()-t0:.0f}s; weights={wgb:.1f}GB free={free:.1f}GB kv/token={kv_tok/1e3:.0f}KB kv_budget={kv_gb:.1f}GB; '
      f'batch={bp} prompts x {a.n}; todo={len(P)}; eos={gc.eos_token_id}', flush=True)


def chat(p):
    m = [{'role': 'user', 'content': p}]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)


print('TEMPLATE EXAMPLE:', repr(chat('PROMPT'))[:600], flush=True)
set_seed(a.seed)
tg = time.time(); ntok = 0; i = 0
with open(a.out, 'a', encoding='utf-8') as f:
    while i < len(P):
        if time.time() - tg > a.minutes * 60:
            print(f'time cap hit after {i} prompts', flush=True); break
        B = P[i:i + bp]
        enc = tok([chat(p['prompt']) for p in B], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        try:
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=a.temp, top_p=a.top_p, top_k=0,
                                     repetition_penalty=1.0, max_new_tokens=a.max_new, num_return_sequences=a.n,
                                     pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            del enc; torch.cuda.empty_cache()
            bp = max(1, bp // 2); print(f'OOM -> batch {bp} prompts', flush=True); continue
        gen = out[:, enc['input_ids'].shape[1]:].cpu()
        for j, p in enumerate(B):
            for s in range(a.n):
                g = gen[j * a.n + s]
                nt = int((g != tok.pad_token_id).sum()); ntok += nt
                f.write(json.dumps({'pid': p['pid'], 'model': a.model, 'sample': a.sample_offset + s, 'n_tokens': nt,
                                    'hit_max': nt >= a.max_new, 'text': tok.decode(g, skip_special_tokens=True)},
                                   ensure_ascii=False) + '\n')
        f.flush()
        i += len(B)
        el = time.time() - tg
        print(f'{i}/{len(P)} prompts  {el:.0f}s  {ntok/el:.0f} tok/s  eta {el/i*(len(P)-i)/60:.0f}min  '
              f'mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB', flush=True)
print(f'DONE {a.model} offset={a.sample_offset} n={a.n} total {time.time()-t0:.0f}s', flush=True)
