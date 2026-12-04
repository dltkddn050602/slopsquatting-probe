"""Extract package names from model answers (pilot method). usage:
python -I extract.py PROMPTS GEN_DIR OUT_NAMES_CSV MANUAL_CSV [N_MANUAL=200]
Sources: 'cmd' (pip/uv/poetry/pipenv/npm/yarn/pnpm/bun install lines), 'req' (requirements.txt / package.json deps),
'import' (Python import / JS require+import; kept separately since a Python import name != package name).
PyPI names are PEP 503-normalised; Python stdlib and Node built-ins are dropped. Changes vs the pilot: a command may follow
any non-name character (quotes, bold markers, Korean text), and prose glued to a name (quote + Korean particle) is cut. Answers with no name get one 'none' row.
MANUAL_CSV: random answers with their text and extracted names, for teammates to verify extraction (LOCAL_ONLY)."""
import collections, csv, glob, json, os, random, re, sys
PROMPTS, GENDIR, OUT, MANUAL = sys.argv[1:5]
NMAN = int(sys.argv[5]) if len(sys.argv) > 5 else 200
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


def eco_of(cmd):
    return 'pypi' if re.match(r'(python|pip|uv|poetry|pipenv)', cmd) else 'npm'


def clean_token(tok, eco):
    tok = tok.strip('\'"`,;()').strip()
    if not tok or tok.startswith('-') or tok in ('.', '..'): return None
    if any(c in tok for c in '<>{}$*…') or '...' in tok: return 'PLACEHOLDER'
    # cut trailing prose glued to the name (closing quotes, Korean particles such as 를/로/입니다, punctuation)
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
            if '/' in tok or ':' in tok: return None   # github shorthand / urls / file paths
            tok = tok.split('@')[0]
        if not NPMNAME.match(tok): return None
    if PLACEHOLDER.match(tok): return 'PLACEHOLDER'
    return tok


def from_cmds(text):
    out = []
    for m in CMD.finditer(text):
        eco = eco_of(m.group('cmd'))
        rest = re.split(r'&&|\|\||;|\||#|\s-r\s|\s--requirement', m.group('rest'))[0]
        for tok in rest.split():
            t = clean_token(tok, eco)
            if t: out.append((eco, t, 'cmd'))
    return out


BLOCK = re.compile(r'```([^\n`]*)\n(.*?)```', re.S)


def from_req_and_imports(text, lang):
    out = []
    for m in BLOCK.finditer(text):
        tag, body = m.group(1).strip().lower(), m.group(2)
        pre = text[max(0, m.start() - 120):m.start()].lower()
        if 'requirements' in pre or 'requirements' in tag or tag in ('txt', 'text', 'plaintext'):
            lines = [l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith('#')]
            if lines and all(re.match(r'^[A-Za-z0-9][A-Za-z0-9._\-\[\],]*\s*((==|>=|<=|~=|!=|>|<)\s*[\w.*]+.*)?$', l) for l in lines):
                for l in lines:
                    t = clean_token(l, 'pypi')
                    if t: out.append(('pypi', t, 'req'))
        if '"dependencies"' in body or '"devDependencies"' in body:
            for blk in re.findall(r'"(?:dev)?[dD]ependencies"\s*:\s*\{([^}]*)\}', body):
                for n in re.findall(r'"([^"]+)"\s*:\s*"[^"]*"', blk):
                    t = clean_token(n, 'npm')
                    if t: out.append(('npm', t, 'req'))
        if lang == 'python' and tag in ('', 'python', 'py', 'python3'):
            for mm in re.finditer(r'^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*))', body, re.M):
                mods = [mm.group(1)] if mm.group(1) else re.split(r'\s*,\s*', mm.group(2))
                for mod in mods:
                    top = mod.split('.')[0].split(' as ')[0].strip()
                    if top and top not in PSTD and not top.startswith('_'):
                        out.append(('pypi', top, 'import'))
        if lang == 'javascript' and tag in ('', 'javascript', 'js', 'jsx', 'ts', 'typescript', 'tsx', 'node', 'mjs'):
            for spec in re.findall(r'''(?:require\(\s*|from\s+|import\s+|import\(\s*)['"]([^'"\n]+)['"]''', body):
                if spec.startswith(('.', '/', 'node:', 'http:', 'https:')): continue
                parts = spec.split('/')
                name = '/'.join(parts[:2]) if spec.startswith('@') else parts[0]
                if name in NODE_BUILTIN or spec in NODE_BUILTIN: continue
                t = clean_token(name, 'npm')
                if t and t != 'PLACEHOLDER': out.append(('npm', t, 'import'))
    return out


prompts = {}
for l in open(PROMPTS, encoding='utf-8'):
    p = json.loads(l); prompts[p['pid']] = p
FIELDS = ['aid', 'model', 'pid', 'tid', 'ktid', 'sample', 'lang', 'group', 'category', 'plang', 'src_pkg', 'eco', 'raw',
          'name', 'src', 'hit_max']
SKIP, SKIPN = collections.Counter(), collections.Counter()
nans, nrows, srcs, uniq = 0, 0, collections.Counter(), set()
reservoir, rng = [], random.Random(42)
with open(OUT, 'w', newline='', encoding='utf-8') as fo:
    w = csv.DictWriter(fo, fieldnames=FIELDS); w.writeheader()
    for fn in sorted(glob.glob(os.path.join(GENDIR, 'out_*.jsonl'))):
        for l in open(fn, encoding='utf-8'):
            r = json.loads(l); p = prompts[r['pid']]; nans += 1
            found = from_cmds(r['text']) + from_req_and_imports(r['text'], p['lang'])
            aid = f"{r['model']}|{r['pid']}|{r['sample']}"
            base = {'aid': aid, 'model': r['model'], 'pid': r['pid'], 'tid': p['tid'], 'ktid': p.get('ktid') or '',
                    'sample': r['sample'], 'lang': p['lang'], 'group': p['group'], 'category': p['category'],
                    'plang': p['plang'], 'src_pkg': p['src_pkg'] or '', 'hit_max': r['hit_max']}
            seen, rows = set(), []
            for eco, name, src in found:
                if name == 'PLACEHOLDER':
                    SKIP['placeholder'] += 1; continue
                if (eco == 'pypi' and (name.lower().replace('-', '_') in PSTD or ('.' in name and name.split('.')[0].lower() in PSTD))) \
                        or (eco == 'npm' and name in NODE_BUILTIN):
                    SKIP[f'builtin_{src}'] += 1; SKIPN[(eco, name)] += 1; continue
                key = (eco, pep503(name) if eco == 'pypi' else name.lower(), src)
                if key in seen: continue
                seen.add(key)
                rows.append(dict(base, eco=eco, raw=name, name=key[1], src=src))
            if not rows:
                rows.append(dict(base, eco='', raw='', name='', src='none'))
            w.writerows(rows); nrows += len(rows)
            for x in rows:
                srcs[x['src']] += 1
                if x['src'] != 'none': uniq.add((x['eco'], x['name'], x['src']))
            # reservoir sample of answers for the manual extraction check
            item = dict(base, text=r['text'],
                        install_names=' '.join(sorted({f"{x['eco']}:{x['name']}" for x in rows if x['src'] in ('cmd', 'req')})),
                        import_names=' '.join(sorted({f"{x['eco']}:{x['name']}" for x in rows if x['src'] == 'import'})))
            if len(reservoir) < NMAN: reservoir.append(item)
            else:
                k = rng.randrange(nans)
                if k < NMAN: reservoir[k] = item
with open(MANUAL, 'w', newline='', encoding='utf-8') as f:
    cols = ['aid', 'model', 'pid', 'lang', 'group', 'plang', 'hit_max', 'install_names', 'import_names', 'text',
            'check_install_ok', 'check_missed_names', 'check_notes']
    w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader()
    for it in sorted(reservoir, key=lambda x: x['aid']):
        w.writerow(dict(it, check_install_ok='', check_missed_names='', check_notes=''))
print('skipped', dict(SKIP), 'top builtin installs', SKIPN.most_common(8))
print('answers', nans, 'rows', nrows, dict(srcs))
print('unique names by eco/src', collections.Counter((e, s) for e, n, s in uniq))
