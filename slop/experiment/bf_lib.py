"""Turn extracted JSONL records into one flat table of text fields + structural features (no network)."""
import hashlib, json, os, re, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkgextract as px

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = f'{BASE}/data/extracted'
LIFECYCLE = ('preinstall', 'install', 'postinstall', 'prepare', 'preuninstall', 'postuninstall')


def files_text(files):
    toks = []
    for p in files:
        base = p.rsplit('/', 1)[-1]
        ext = base.rsplit('.', 1)[-1].lower() if '.' in base else 'noext'
        toks += [f'F:{p}', f'B:{base}', f'E:{ext}', f'D:{p.count("/")}']
    return ' '.join(toks)


def row(r):
    eco = r['eco']
    d = dict(eco=eco, label=r['label'], source=r['source'], name=r['name'], n_files=r['n_files'],
             total_size=r['total_size'], fmt=r['format'], disc_date=r.get('disc_date', ''))
    readme = r.get('readme', '')
    scripts, other = '', ''
    if eco == 'npm':
        try:
            pj = json.loads(r.get('package_json') or '{}')
            if not isinstance(pj, dict):
                pj = {}
        except Exception:
            pj = {}
        desc = pj.get('description') or ''
        desc = desc if isinstance(desc, str) else json.dumps(desc)
        ver = str(pj.get('version', ''))
        sc = pj.get('scripts') or {}
        sc = sc if isinstance(sc, dict) else {}
        scripts = ' '.join(f'SCRIPT_{k} {v}' for k, v in sc.items() if isinstance(v, str))
        has_install = any(k in sc for k in LIFECYCLE)
        deps = list((pj.get('dependencies') or {}) if isinstance(pj.get('dependencies'), dict) else {})
        kw = pj.get('keywords') or []
        kw = kw if isinstance(kw, list) else [str(kw)]
        author = pj.get('author') or ''
        author = author.get('name', '') if isinstance(author, dict) else str(author)
        other = ' '.join(['DEP_' + x for x in deps] + ['KW_' + str(x) for x in kw] +
                         [f'LICENSE_{pj.get("license", "none")}', 'HASREPO' if pj.get('repository') else 'NOREPO',
                          'HASAUTHOR' if author else 'NOAUTHOR', 'HASMAIN' if pj.get('main') else 'NOMAIN',
                          'HASBIN' if pj.get('bin') else 'NOBIN'])
        d.update(n_deps=len(deps), has_repo=int(bool(pj.get('repository'))), has_author=int(bool(author)),
                 has_license=int(bool(pj.get('license'))), n_keywords=len(kw), has_install_script=int(has_install),
                 n_scripts=len(sc))
    else:
        hdr, body = px.parse_pkginfo(r.get('pkg_info', ''))
        desc = hdr.get('summary', '') if hdr.get('summary', 'UNKNOWN') != 'UNKNOWN' else ''
        ver = hdr.get('version', '')
        if not readme:
            readme = body
        setup = r.get('setup_py', '')
        scripts = setup + '\n' + r.get('setup_cfg', '') + '\n' + r.get('pyproject', '')
        req = re.findall(r'^Requires-Dist:\s*([A-Za-z0-9_.\-]+)', r.get('pkg_info', ''), re.M)
        author = hdr.get('author', '') or hdr.get('author-email', '')
        other = ' '.join(['DEP_' + x.lower() for x in req] +
                         [f'LICENSE_{hdr.get("license", "none")[:30]}', 'HASREPO' if hdr.get('home-page') or 'Project-URL' in r.get('pkg_info', '') else 'NOREPO',
                          'HASAUTHOR' if author and author != 'UNKNOWN' else 'NOAUTHOR'])
        d.update(n_deps=len(req), has_repo=int(bool(hdr.get('home-page') or 'Project-URL' in r.get('pkg_info', ''))),
                 has_author=int(bool(author and author != 'UNKNOWN')), has_license=int(bool(hdr.get('license'))),
                 n_keywords=len((hdr.get('keywords') or '').split(',')) if hdr.get('keywords') else 0,
                 has_install_script=int('setup.py' in r['files']),
                 setup_has_cmdclass=int('cmdclass' in setup), n_scripts=0)
    d.update(version=ver, desc=desc[:2000], readme=readme[:5000], scripts=scripts[:20000],
             files=files_text(r['files']), other=other[:5000],
             desc_empty=int(not desc.strip()), readme_missing=int(not readme.strip()),
             readme_len=len(readme), name_len=len(r['name']), name_has_digit=int(bool(re.search(r'\d', r['name']))),
             scoped=int(r['name'].startswith('@')))
    # template fingerprint for leakage-aware grouping
    fp = hashlib.md5((desc.strip().lower() + '|' + ' '.join(sorted(p.rsplit('/', 1)[-1] for p in r['files'])) + '|' +
                      re.sub(r'\s+', ' ', scripts[:3000])).encode()).hexdigest()[:12]
    d['fingerprint'] = fp
    return d


