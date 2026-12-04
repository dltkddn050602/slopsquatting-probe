"""Index OSV malicious-package advisories (MAL-*) by package name from the OSV bulk zips.
Download first (data only, never executed):
  curl -o OSV_DIR/PyPI_all.zip https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip
  curl -o OSV_DIR/npm_all.zip  https://osv-vulnerabilities.storage.googleapis.com/npm/all.zip
usage: python -I osv_index.py OSV_DIR OUT_JSON
Output: {'built_at', 'zips': {...}, 'mal': {'pypi': {name: [{id, published, withdrawn}]}, 'npm': {...}}}
PyPI names are PEP 503-normalised, npm names lower-cased. The zip members are read in memory only."""
import json, os, re, sys, time, zipfile
OSV, OUT = sys.argv[1:3]
pep503 = lambda n: re.sub(r'[-_.]+', '-', n).lower()
res = {'built_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'zips': {}, 'mal': {'pypi': {}, 'npm': {}}}
for eco, fn, osv_eco in (('pypi', 'PyPI_all.zip', 'PyPI'), ('npm', 'npm_all.zip', 'npm')):
    path = os.path.join(OSV, fn)
    n_all = n_mal = 0
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if not info.filename.endswith('.json') or info.file_size > 5_000_000: continue
            n_all += 1
            if not os.path.basename(info.filename).startswith('MAL-'): continue
            try:
                d = json.loads(z.read(info))
            except Exception:
                continue
            n_mal += 1
            for a in d.get('affected') or []:
                p = a.get('package') or {}
                if p.get('ecosystem') != osv_eco or not isinstance(p.get('name'), str): continue
                key = pep503(p['name']) if eco == 'pypi' else p['name'].lower()
                res['mal'][eco].setdefault(key, []).append({'id': d.get('id'), 'published': d.get('published'),
                                                            'withdrawn': d.get('withdrawn')})
    res['zips'][eco] = {'file': fn, 'mtime': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(path))),
                        'entries': n_all, 'mal_entries': n_mal, 'mal_names': len(res['mal'][eco])}
    print(eco, res['zips'][eco], flush=True)
json.dump(res, open(OUT, 'w'))
