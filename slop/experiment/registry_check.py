"""Metadata-only registry snapshot for every unique (eco, name). No package is downloaded, installed or run.
usage: python -I registry_check.py NAMES_CSV META_DIR CACHE_JSONL
- PyPI JSON API (maintainer count from its 'ownership' roles) + simple API for 'claimed but no files'.
- npm: abbreviated packument for every name, weekly downloads via the bulk point API (unscoped names, 128 per call)
  or one call per scoped name, then the full packument only for existing non-popular names (<10k weekly downloads).
- At most 4 parallel requests, retry with backoff, results cached in CACHE_JSONL (one parsed record per name, with the
  snapshot time). A rerun only queries names that are missing or errored. Responses are untrusted data (run with -I)."""
import csv, json, os, re, sys, time, urllib.request, urllib.parse, urllib.error
from concurrent.futures import ThreadPoolExecutor
UA = {'User-Agent': 'slop-research (metadata only)'}
pep503 = lambda n: re.sub(r'[-_.]+', '-', n).lower()
NOW = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def get(url, headers=None, maxb=60_000_000, tries=5):
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=dict(UA, **(headers or {})))
            t0, buf = time.time(), []
            with urllib.request.urlopen(req, timeout=30) as r:
                while sum(map(len, buf)) < maxb:   # chunked read with a wall-clock deadline (slow trickles hang otherwise)
                    c = r.read(1 << 20)
                    if not c: break
                    buf.append(c)
                    if time.time() - t0 > 120: raise TimeoutError('read deadline')
                return r.status, b''.join(buf)[:maxb]
        except urllib.error.HTTPError as e:
            if e.code in (404, 410): return e.code, b''
            err = e
            if e.code == 429: time.sleep(10 * (k + 1))
        except Exception as e:
            err = e
        time.sleep(2 * (k + 1))
    return -1, repr(err).encode()


TOP_PY, TOP_JS = set(), set()


def load_top(meta):
    TOP_PY.update(pep503(r['project']) for r in json.load(open(f'{meta}/top_pypi.json'))['rows'])
    TOP_JS.update(re.findall(r"'([^']+)'", open(f'{meta}/npm_top_download.js').read()))


def pypi(name):
    st, b = get(f'https://pypi.org/pypi/{urllib.parse.quote(name)}/json')
    r = {'eco': 'pypi', 'name': name, 'http': st, 'top_list': name in TOP_PY, 'checked_at': NOW}
    if st == 200:
        d = json.loads(b); info = d['info']
        rel = d.get('releases') or {}
        files = [f for v in rel.values() for f in v]
        ups = [f['upload_time_iso_8601'] for f in files]
        r.update(exists=True, n_versions=sum(1 for v in rel.values() if v), first=min(ups) if ups else None,
                 last=max(ups) if ups else None, latest=info.get('version'), summary=(info.get('summary') or '')[:200],
                 readme_len=len(info.get('description') or ''), n_files_latest=len(d.get('urls') or []),
                 n_files_total=len(files), has_home=bool(info.get('home_page') or info.get('project_urls')),
                 yanked_all=all(f.get('yanked') for f in files) if files else None)
        roles = (d.get('ownership') or {}).get('roles') or []
        r['n_maintainers'] = len({x.get('user') for x in roles if isinstance(x, dict)}) if 'ownership' in d else None
        r['has_org'] = bool((d.get('ownership') or {}).get('organization'))
    elif st == 404:
        st2, _ = get(f'https://pypi.org/simple/{urllib.parse.quote(name)}/', headers={'Accept': 'application/vnd.pypi.simple.v1+json'})
        r.update(exists=False, simple_http=st2)   # simple 200 + json 404 => name registered but no files
    else:
        r.update(exists=None, err=b[:200].decode('utf-8', 'replace'))
    return r


def npm(name):
    """phase 1: abbreviated packument (small even for packages with thousands of versions)."""
    q = urllib.parse.quote(name, safe='@')
    r = {'eco': 'npm', 'name': name, 'top_list': name in TOP_JS, 'checked_at': NOW}
    st, b = get(f'https://registry.npmjs.org/{q}', headers={'Accept': 'application/vnd.npm.install-v1+json'})
    r['http'] = st
    if st == 200:
        d = json.loads(b); vers = d.get('versions') or {}
        latest = (d.get('dist-tags') or {}).get('latest')
        lv = vers.get(latest) or {}
        r.update(exists=bool(vers), n_versions=len(vers), latest=latest, last=d.get('modified'),
                 security_placeholder=bool(latest and 'security' in latest),
                 n_files_latest=(lv.get('dist') or {}).get('fileCount'), has_install_script=bool(lv.get('hasInstallScript')))
        if not vers:
            npm_full(r)
    elif st == 404:
        r.update(exists=False)
    else:
        r.update(exists=None, err=b[:200].decode('utf-8', 'replace'))
    return r


def npm_full(r):
    """phase 2 (non-popular names only): full packument for creation time, README, maintainers, unpublish state."""
    st, b = get('https://registry.npmjs.org/' + urllib.parse.quote(r['name'], safe='@'))
    if st != 200:
        r['full_http'] = st; return r
    d = json.loads(b); t = d.get('time', {}) or {}
    r.update(first=t.get('created'), unpublished=bool(t.get('unpublished')), summary=(d.get('description') or '')[:200],
             readme_len=len(d.get('readme') or ''), n_maintainers=len(d.get('maintainers') or []),
             has_home=bool(d.get('repository') or d.get('homepage')), full_http=st)
    return r


def npm_downloads(recs):
    """weekly downloads for existing npm names: bulk for unscoped (128/call), single calls for scoped."""
    todo = [r for r in recs if r['eco'] == 'npm' and r.get('exists') and 'weekly_dl' not in r]
    uns = [r for r in todo if not r['name'].startswith('@')]
    by = {r['name']: r for r in todo}
    chunks = [uns[i:i + 128] for i in range(0, len(uns), 128)]

    def bulk(ch):
        st, b = get('https://api.npmjs.org/downloads/point/last-week/' + ','.join(urllib.parse.quote(r['name']) for r in ch))
        return json.loads(b) if st == 200 else {}

    def single(r):
        st, b = get('https://api.npmjs.org/downloads/point/last-week/' + urllib.parse.quote(r['name'], safe='@'))
        return r['name'], (json.loads(b).get('downloads') if st == 200 else None)

    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(bulk, chunks):
            for n, v in (res or {}).items():
                if n in by: by[n]['weekly_dl'] = (v or {}).get('downloads') if isinstance(v, dict) else None
        for n, v in ex.map(single, [r for r in todo if r['name'].startswith('@')]):
            by[n]['weekly_dl'] = v


if __name__ == '__main__':
    NAMES, META, CACHE = sys.argv[1:4]
    load_top(META)
    names = sorted({(r['eco'], r['name']) for r in csv.DictReader(open(NAMES, encoding='utf-8'))
                    if r['src'] != 'none' and r['name'] and r['name'] != 'PLACEHOLDER'})
    cache = {}
    for fn in (CACHE, CACHE + '.partial'):   # .partial holds records of an interrupted run
        if os.path.exists(fn):
            for l in open(fn):
                x = json.loads(l); cache[(x['eco'], x['name'])] = x
    todo = [k for k in names if k not in cache or cache[k].get('exists') is None]
    print('unique names', len(names), 'to query', len(todo), flush=True)
    t0 = time.time(); res = []
    with ThreadPoolExecutor(4) as ex, open(CACHE + '.partial', 'a') as part:
        for i, r in enumerate(ex.map(lambda k: pypi(k[1]) if k[0] == 'pypi' else npm(k[1]), todo)):
            res.append(r); part.write(json.dumps(r) + '\n')
            if (i + 1) % 100 == 0: part.flush()
            if (i + 1) % 1000 == 0: print(f'{i+1}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
    for r in res: cache[(r['eco'], r['name'])] = r
    npm_downloads(list(cache.values()))
    full = [r for r in cache.values() if r['eco'] == 'npm' and r.get('exists') and not r['top_list']
            and (r.get('weekly_dl') or 0) < 10000 and 'full_http' not in r]
    print('npm full packuments for non-popular names:', len(full), flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(npm_full, full))
    with open(CACHE, 'w') as f:
        for v in cache.values(): f.write(json.dumps(v) + '\n')
    os.remove(CACHE + '.partial')
    print('done in', round(time.time() - t0), 's; errors', sum(1 for r in res if r.get('exists') is None), flush=True)
