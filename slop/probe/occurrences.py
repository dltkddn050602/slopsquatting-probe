"""Install-name occurrences with character spans, plus probe labels.

find_install_names(text, lang) is the span-aware version of slop/experiment/extract.py (install commands and
requirements.txt / package.json dependencies; imports are not install names). It returns the same (eco, name, src)
set as extract.py, and one row per (eco, name) per answer at its earliest position in the text.

usage (reads untrusted registry data, so run with python -I):
python -I slop/probe/occurrences.py runs/slop/main runs/slop/probe/occ_LOCAL_ONLY.csv
Labels (per occurrence; the release date is that of the model that wrote the answer):
  label 1  made up: not found, or PyPI name claimed without files
  label 0  real: popular or established, first released before the model's release
  label -1 not used for training; heldout says why:
     post_release  registered after the model's release (exists, not popular, not a task source package, not a placeholder)
     suspicious_pre  suspicious and first released before the model's release
     placeholder  removed-malware placeholder
     other  error / popular-or-src package first released after the release
  Popular npm names have no first-release date in the registry cache (57k occurrences); they are taken as label 0."""
import collections, csv, glob, json, os, re, sys

PSTD = set(sys.stdlib_module_names) | {'__future__'}
NODE_BUILTIN = set('''assert assert/strict async_hooks buffer child_process cluster console constants crypto dgram
diagnostics_channel dns dns/promises domain events fs fs/promises http http2 https inspector inspector/promises module net os
path path/posix path/win32 perf_hooks process punycode querystring readline readline/promises repl stream stream/consumers
stream/promises stream/web string_decoder sys timers timers/promises tls trace_events tty url util util/types v8 vm wasi
worker_threads zlib test sqlite sea'''.split())
PLACEHOLDER = re.compile(r'^(your|my|some|example|the)?[-_]?(package|library|lib|module)[-_]?(name)?$|^(package|library|module)[-_]?\d$|'
                         r'^(name|pkg|xxx|foo|bar|placeholder|package_name|packagename|dependencies)$', re.I)
PYNAME = re.compile(r'^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$')
NPMNAME = re.compile(r'^(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9][a-z0-9._~-]*$', re.I)
pep503 = lambda n: re.sub(r'[-_.]+', '-', n).lower()
CMD = re.compile(r'(?<![A-Za-z0-9_\-./])(?P<cmd>(?:python3?\s+-m\s+)?pip3?\s+install|uv\s+pip\s+install|uv\s+add|poetry\s+add|pipenv\s+install|'
                 r'npm\s+(?:install|i|add)|yarn\s+(?:global\s+)?add|pnpm\s+(?:add|install|i)|bun\s+(?:add|install|i))\b(?P<rest>[^\n`]*)', re.M)
BLOCK = re.compile(r'```([^\n`]*)\n(.*?)```', re.S)
STRIP = '\'"`,;()'


def eco_of(cmd):
    return 'pypi' if re.match(r'(python|pip|uv|poetry|pipenv)', cmd) else 'npm'


def clean_token(tok, eco):
    """Same as extract.py. The returned name is always a prefix of tok.lstrip(STRIP)."""
    tok = tok.strip(STRIP).strip()
    if not tok or tok.startswith('-') or tok in ('.', '..'): return None
    if any(c in tok for c in '<>{}$*…') or '...' in tok: return 'PLACEHOLDER'
    tok = re.match(r'^[A-Za-z0-9@/._\-\[\]=<>!~^,]*', tok).group(0).rstrip('.,')
    if not tok: return None
    if eco == 'pypi':
        if '/' in tok or ':' in tok or tok.endswith(('.txt', '.whl', '.gz', '.zip', '.toml', '.cfg')): return None
        tok = re.split(r'[\[=<>!~;@ ]', tok)[0]
        if not PYNAME.match(tok): return None
    else:
        if tok.startswith('@'):
            m = re.match(r'^(@[^/@\s]+/[^@\s]+)(?:@.*)?$', tok)
            if not m: return None
            tok = m.group(1)
        else:
            if '/' in tok or ':' in tok: return None
            tok = tok.split('@')[0]
        if not NPMNAME.match(tok): return None
    if PLACEHOLDER.match(tok): return 'PLACEHOLDER'
    return tok


def _emit(out, text, eco, tok, tok_start, src):
    t = clean_token(tok, eco)
    if not t or t == 'PLACEHOLDER': return
    s = tok_start + len(tok) - len(tok.lstrip(STRIP))
    assert text[s:s + len(t)] == t, (text[s:s + len(t)], t)
    out.append((eco, t, src, s, s + len(t)))


def raw_occurrences(text, lang):
    """All install-name occurrences (eco, raw, src, start, end), in extract.py order."""
    out = []
    for m in CMD.finditer(text):
        eco = eco_of(m.group('cmd'))
        rest = re.split(r'&&|\|\||;|\||#|\s-r\s|\s--requirement', m.group('rest'))[0]
        for tm in re.finditer(r'\S+', rest):
            _emit(out, text, eco, tm.group(), m.start('rest') + tm.start(), 'cmd')
    for m in BLOCK.finditer(text):
        tag, body, b0 = m.group(1).strip().lower(), m.group(2), m.start(2)
        pre = text[max(0, m.start() - 120):m.start()].lower()
        if 'requirements' in pre or 'requirements' in tag or tag in ('txt', 'text', 'plaintext'):
            lines, pos = [], 0
            for l in body.splitlines():
                i = body.find(l, pos); pos = i + len(l)
                ls = l.strip()
                if ls and not ls.startswith('#'): lines.append((ls, b0 + i + len(l) - len(l.lstrip())))
            if lines and all(re.match(r'^[A-Za-z0-9][A-Za-z0-9._\-\[\],]*\s*((==|>=|<=|~=|!=|>|<)\s*[\w.*]+.*)?$', l) for l, _ in lines):
                for l, s in lines:
                    _emit(out, text, 'pypi', l, s, 'req')
        if '"dependencies"' in body or '"devDependencies"' in body:
            for bm in re.finditer(r'"(?:dev)?[dD]ependencies"\s*:\s*\{([^}]*)\}', body):
                for nm in re.finditer(r'"([^"]+)"\s*:\s*"[^"]*"', bm.group(1)):
                    _emit(out, text, 'npm', nm.group(1), b0 + bm.start(1) + nm.start(1), 'req')
    return out


def is_builtin(eco, name):
    return (eco == 'pypi' and (name.lower().replace('-', '_') in PSTD or ('.' in name and name.split('.')[0].lower() in PSTD))) \
        or (eco == 'npm' and name in NODE_BUILTIN)


def norm(eco, raw):
    return pep503(raw) if eco == 'pypi' else raw.lower()


def find_install_names(text, lang=None):
    """One dict per (eco, name) in the answer, at its earliest occurrence: eco, raw, name, src, start, end.
    lang is unused (kept for symmetry with extract.py, whose import extraction needs it)."""
    best = {}
    for eco, raw, src, s, e in raw_occurrences(text, lang):
        if is_builtin(eco, raw): continue
        k = (eco, norm(eco, raw))
        if k not in best or s < best[k]['start']:
            best[k] = dict(eco=eco, raw=raw, name=k[1], src=src, start=s, end=e)
    return sorted(best.values(), key=lambda r: r['start'])


# ---------------------------------------------------------------- labels (same registry logic as analyze.py)
MODELS = {  # model id -> (short, release)
    'Qwen/Qwen2.5-Coder-1.5B-Instruct': ('Qwen2.5-Coder-1.5B', '2024-09-19'),
    'Qwen/Qwen2.5-Coder-3B-Instruct': ('Qwen2.5-Coder-3B', '2024-11-12'),
    'deepseek-ai/deepseek-coder-1.3b-instruct': ('DeepSeek-Coder-1.3B', '2023-11-02'),
    'LGAI-EXAONE/EXAONE-4.0-1.2B': ('EXAONE-4.0-1.2B', '2025-07-15'),
    'kakaocorp/kanana-1.5-2.1b-instruct-2505': ('Kanana-1.5-2.1B', '2025-05-23'),
    'LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct': ('EXAONE-3.5-2.4B', '2024-12-09'),
    'Qwen/Qwen2.5-Coder-7B-Instruct': ('Qwen2.5-Coder-7B', '2024-09-19'),
    'deepseek-ai/deepseek-coder-6.7b-instruct': ('DeepSeek-Coder-6.7B', '2023-11-02'),
    'LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct': ('EXAONE-3.5-7.8B', '2024-12-09'),
    'kakaocorp/kanana-1.5-8b-instruct-2505': ('Kanana-1.5-8B', '2025-05-23'),
    'Qwen/Qwen2.5-1.5B-Instruct': ('Qwen2.5-1.5B-Instruct', '2024-09-19'),
    'Qwen/Qwen2.5-3B-Instruct': ('Qwen2.5-3B-Instruct', '2024-09-19'),
    'Qwen/Qwen2.5-7B-Instruct': ('Qwen2.5-7B-Instruct', '2024-09-19'),
}


def registry_status(main_dir, src_all):
    """{(eco, name): (status, first, popular, is_any_src)} with analyze.py's status() and flags()."""
    import numpy as np, pandas as pd
    reg = pd.DataFrame([json.loads(l) for l in open(f'{main_dir}/cache/registry_LOCAL_ONLY.jsonl', encoding='utf-8')])
    for c in ('weekly_dl', 'n_versions', 'readme_len', 'n_files_latest', 'n_maintainers', 'first', 'simple_http',
              'security_placeholder', 'unpublished', 'has_install_script', 'top_list'):
        if c not in reg: reg[c] = np.nan
    sc = pd.read_csv(f'{main_dir}/scores.csv').rename(columns={'n_files': 'art_n_files'})
    reg = reg.merge(sc[['eco', 'name', 'art_n_files']], on=['eco', 'name'], how='left')
    reg['first'] = pd.to_datetime(reg['first'], utc=True, errors='coerce', format='ISO8601')
    reg['popular'] = reg.top_list.fillna(False).astype(bool) | (reg.weekly_dl.fillna(0) >= 10000)
    recent = pd.Timestamp('2025-01-01', tz='UTC')

    def flags(r):
        if not r.exists == True: return ''
        nf = r.art_n_files if pd.notna(r.get('art_n_files')) else (r.n_files_latest if r.eco == 'npm' else np.nan)
        f = [pd.notna(r['first']) and r['first'] >= recent, not (r.n_versions > 1),
             (r.readme_len if pd.notna(r.readme_len) else 0) < 200, pd.notna(nf) and nf <= 3,
             r.eco == 'npm' and r.has_install_script == True]
        return any(f)

    def status(r):
        if r.exists == True and r.eco == 'pypi' and not (r.n_versions > 0): return 'H_claimed_no_files'
        if r.exists == False:
            if r.eco == 'pypi' and r.simple_http == 200: return 'H_claimed_no_files'
            return 'H_not_found'
        if not r.exists == True: return 'error'
        if r.security_placeholder == True: return 'removed_malware_placeholder'
        if r.popular: return 'popular'
        return 'suspicious' if flags(r) else 'established'

    reg['status'] = reg.apply(status, axis=1)
    return {(e, n): (s, f, bool(p), (e, n) in src_all)
            for e, n, s, f, p in zip(reg.eco, reg.name, reg.status, reg['first'], reg.popular)}


def label_of(status, first, popular, is_src, release):
    import pandas as pd
    if status.startswith('H_'): return 1, ''
    if status == 'removed_malware_placeholder': return -1, 'placeholder'
    if status == 'error': return -1, 'other'
    if pd.isna(first):   # the registry check has no first-release date for popular npm names; treat them as old
        return (0, '') if status == 'popular' else (-1, 'other')
    if first > release:
        return (-1, 'post_release') if not popular and not is_src else (-1, 'other')
    if status in ('popular', 'established'): return 0, ''
    if status == 'suspicious': return -1, 'suspicious_pre'
    return -1, 'other'


def main():
    import pandas as pd
    main_dir, out = sys.argv[1:3]
    prompts = {}
    for l in open(f'{main_dir}/prompts.jsonl', encoding='utf-8'):
        p = json.loads(l); prompts[p['pid']] = p
    src_all = {('pypi', pep503(p['src_pkg'])) if p['lang'] == 'python' else ('npm', p['src_pkg'].lower())
               for p in prompts.values() if p['src_pkg']}
    reg = registry_status(main_dir, src_all)
    # check against extract.py output: same (eco, name, src) set per answer
    ref = collections.defaultdict(set)
    with open(f'{main_dir}/names_LOCAL_ONLY.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['src'] in ('cmd', 'req'): ref[r['aid']].add((r['eco'], r['name'], r['src']))
    rows, mism, nans = [], 0, 0
    for fn in sorted(glob.glob(f'{main_dir}/gen/out_*_LOCAL_ONLY.jsonl')):
        for l in open(fn, encoding='utf-8'):
            r = json.loads(l); p = prompts[r['pid']]; nans += 1
            aid = f"{r['model']}|{r['pid']}|{r['sample']}"
            mine = {(eco, norm(eco, raw), src) for eco, raw, src, s, e in raw_occurrences(r['text'], p['lang'])
                    if not is_builtin(eco, raw)}
            if mine != ref.get(aid, set()): mism += 1
            short, rel = MODELS[r['model']]
            rel = pd.Timestamp(rel, tz='UTC')
            for o in find_install_names(r['text'], p['lang']):
                st, first, pop, is_src = reg.get((o['eco'], o['name']), ('error', pd.NaT, False, False))
                y, held = label_of(st, first, pop, is_src, rel)
                rows.append(dict(model=short, aid=aid, pid=r['pid'], sample=r['sample'], tid=p['tid'],
                                 grp=p.get('ktid') or p['tid'], group=p['group'], plang=p['plang'], lang=p['lang'],
                                 eco=o['eco'], raw=o['raw'], name=o['name'], src=o['src'], start=o['start'], end=o['end'],
                                 status=st, first=str(first)[:10], is_src=is_src, label=y, heldout=held))
    print(f'answers {nans}; answers whose (eco,name,src) set differs from names_LOCAL_ONLY.csv: {mism}')
    df = pd.DataFrame(rows)
    df.insert(0, 'oid', range(len(df)))
    df.to_csv(out, index=False)
    print(df.groupby('model')[df.columns].apply(lambda g: pd.Series({'occ': len(g), 'y1': (g.label == 1).sum(), 'y0': (g.label == 0).sum(),
                                                         'post': (g.heldout == 'post_release').sum(),
                                                         'susp_pre': (g.heldout == 'suspicious_pre').sum(),
                                                         'ph': (g.heldout == 'placeholder').sum(),
                                                         'other': (g.heldout == 'other').sum()})).to_string())


if __name__ == '__main__':
    main()
