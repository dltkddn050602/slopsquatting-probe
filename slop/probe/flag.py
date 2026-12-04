"""Layer 0 of the guard: score the package names in a coding assistant's answer with the assistant's own internals.

    from flag import load_detector, flag_names
    det = load_detector('runs/slop/probe/detector_EXAONE-4.0-1.2B.npz')
    for r in flag_names(model, tokenizer, prompt, answer, det): print(r)

flag_names finds the install names in the answer (same rules as slop/experiment/extract.py), runs one teacher-forced
forward pass over chat-formatted prompt + answer (cut after the last name), and scores each name with the P12 detector
(hidden state at the chosen layer + logit features) or P1 / P2. It needs no network and no registry access.
Verdict: FLAG when the score is at or above the detector's threshold (5% false-alarm rate on real names in
cross-validation), else ok. The detector is specific to the model it was trained on."""
import os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import chat_ids, plan, run_batch, pick_layers, LOGIT_COLS  # noqa: E402
from occurrences import find_install_names  # noqa: E402


def load_detector(path):
    z = np.load(path)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def _logit_matrix(F):
    cols = list(LOGIT_COLS)
    miss = np.isnan(F[:, [cols.index('pre2_lp'), cols.index('post1_lp')]]).astype(np.float64)
    return np.hstack([np.nan_to_num(F.astype(np.float64)), miss])


def flag_names(model, tokenizer, prompt, answer, det, which='P12'):
    """-> list of dicts (eco, name, start, end, score, prob, verdict, lp_mean), one per install name in the answer."""
    names = find_install_names(answer)
    if not names: return []
    ids, pl = plan(tokenizer, chat_ids(tokenizer, prompt), answer, [(n['start'], n['end']) for n in names])
    keep = [(n, p) for n, p in zip(names, pl) if p is not None]
    if not keep: return []
    cfg = model.config.get_text_config() if hasattr(model.config, 'get_text_config') else model.config
    layers = pick_layers(cfg.num_hidden_layers)
    if det['model'] != getattr(model, 'name_or_path', det['model']) or det['layer'] not in layers:
        raise ValueError(f"detector was trained on {det['model']}, not {getattr(model, 'name_or_path', '?')}")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    F, hl, hm = run_batch(model, layers, [(ids, [p for _, p in keep])], pad)
    L = _logit_matrix(F)
    H = (hl if det['pool'] == 'last' else hm)[:, layers.index(det['layer'])].astype(np.float64)
    X = {'P1': L, 'P2': H, 'P12': np.hstack([H, L])}[which]
    s = ((X - det[f'{which}_mu']) / det[f'{which}_sd']) @ det[f'{which}_w'] + det[f'{which}_b']
    thr = det[f'thr_{which}']
    return [dict(eco=n['eco'], name=n['raw'], start=n['start'], end=n['end'], score=float(v), prob=float(1 / (1 + np.exp(-v))),
                 verdict='FLAG' if v >= thr else 'ok', lp_mean=float(f[1]))
            for (n, _), v, f in zip(keep, s, F)]


def timed_flag_names(model, tokenizer, prompt, answer, det, which='P12'):
    torch.cuda.synchronize(); t = time.perf_counter()
    r = flag_names(model, tokenizer, prompt, answer, det, which)
    torch.cuda.synchronize()
    return r, time.perf_counter() - t
