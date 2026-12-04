"""Read-only, in-memory metadata extraction from package archives.
Nothing is written to disk from the archive and nothing is executed/imported.
Only whitelisted text files are read; everything else contributes its path only."""
import io, json, posixpath, re, tarfile, zipfile

MAXREAD = 300_000      # bytes read per text file
MAXTXT = 20_000        # chars stored per text field
MAXFILES = 400         # paths stored per package
README_RE = re.compile(r'^readme(\.[a-z0-9]+)?$', re.I)


def _members_zip(zf, pwd):
    out = []
    for i in zf.infolist():
        if i.is_dir():
            continue
        out.append((i.filename, i.file_size, lambda i=i: zf.open(i, pwd=pwd).read(MAXREAD)))
    return out


def _members_tar(tf):
    out = []
    for m in tf.getmembers():
        if not m.isfile():
            continue
        out.append((m.name, m.size, lambda m=m: tf.extractfile(m).read(MAXREAD)))
    return out


def _dec(b):
    return b.decode('utf-8', errors='replace')[:MAXTXT]


def find_root(paths, eco):
    def depth(p):
        return p.count('/')
    if eco == 'npm':
        c = [p for p in paths if posixpath.basename(p) == 'package.json' and 'node_modules/' not in p]
    else:
        c = [p for p in paths if posixpath.basename(p) in ('PKG-INFO', 'setup.py', 'pyproject.toml', 'setup.cfg')
             and '.egg-info/' not in p and '.dist-info/' not in p]
        if not c:  # wheel layout
            c = [posixpath.dirname(p) for p in paths if p.endswith('.dist-info/METADATA')]
            if c:
                c = sorted(c, key=depth)
                return posixpath.dirname(c[0]), 'wheel'
    if c:
        c = sorted(c, key=depth)
        return posixpath.dirname(c[0]), 'sdist' if eco == 'pypi' else 'npm'
    return None, 'unknown'


def extract(members, eco):
    """members: list of (path, size, readfn). Returns dict of surface fields."""
    # drop DataDog-added registry snapshot files: they are not part of the package
    members = [m for m in members if not posixpath.basename(m[0]).startswith('package_info-')]
    paths = [m[0] for m in members]
    root, fmt = find_root(paths, eco)
    pre = (root + '/') if root else ''
    rel = []
    for p, s, fn in members:
        if pre and not p.startswith(pre):
            continue
        rel.append((p[len(pre):], s, fn))
    rec = {'format': fmt, 'n_files': len(rel), 'total_size': int(sum(s for _, s, _ in rel)),
           'files': sorted(r for r, _, _ in rel)[:MAXFILES]}
    top = {r: fn for r, _, fn in rel if '/' not in r}
    want = {'package.json': 'package_json', 'setup.py': 'setup_py', 'setup.cfg': 'setup_cfg',
            'pyproject.toml': 'pyproject', 'PKG-INFO': 'pkg_info'}
    for f, key in want.items():
        if f in top:
            rec[key] = _dec(top[f]())
    if fmt == 'wheel':
        for r, _, fn in rel:
            if r.endswith('.dist-info/METADATA') and r.count('/') == 1:
                rec['pkg_info'] = _dec(fn())
                break
    for r in sorted(top):
        if README_RE.match(r):
            rec['readme'] = _dec(top[r]())
            break
    return rec


def from_zip_bytes(b, eco, pwd=None):
    with zipfile.ZipFile(io.BytesIO(b)) as zf:
        return extract(_members_zip(zf, pwd), eco)


def from_tar_bytes(b, eco):
    with tarfile.open(fileobj=io.BytesIO(b), mode='r:*') as tf:
        return extract(_members_tar(tf), eco)


def parse_pkginfo(txt):
    """Minimal RFC822-ish parse of PKG-INFO/METADATA headers + body."""
    hdr, body = {}, ''
    if not txt:
        return hdr, body
    parts = re.split(r'\r?\n\r?\n', txt, maxsplit=1)
    for line in parts[0].splitlines():
        m = re.match(r'^([A-Za-z\-]+):\s?(.*)$', line)
        if m:
            hdr.setdefault(m.group(1).lower(), m.group(2))
    if len(parts) > 1:
        body = parts[1]
    if not body and hdr.get('description'):
        body = hdr['description']
    return hdr, body
