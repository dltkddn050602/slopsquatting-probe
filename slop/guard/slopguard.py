#!/usr/bin/env python3
"""slopguard: a pre-install guard against slopsquatting.

Intercepts an install command (pip/uv/poetry/pipx/pipenv/pdm, npm/yarn/pnpm/bun, npx) before it runs and judges
every package as BLOCK, WARN or PASS from registry metadata + OSV, with evidence.

    slopguard npm install howler.js            # dry run (default): report only, never executes
    slopguard --lang en --json "pip install a b && npm i c"
    slopguard --exec npm install react         # runs the command only on PASS (or after 'y' on WARN)

Exit codes: 0 PASS (or nothing to check / only UNCHECKED), 1 WARN, 2 BLOCK.
Metadata only: nothing is downloaded for execution, imported or installed. Registry/OSV responses are untrusted
data: sizes are capped and every string shown to the user is sanitised.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass, field, asdict, fields

__version__ = '0.1.0'
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('SLOPGUARD_DATA', os.path.join(HERE, 'data'))
DEFAULT_CACHE = os.environ.get('SLOPGUARD_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'slopguard', 'cache.json'))
UA = f'slopguard/{__version__} (pre-install metadata check; metadata only)'
ORDER = {'PASS': 0, 'UNCHECKED': 1, 'WARN': 2, 'BLOCK': 3}
EXIT = {'PASS': 0, 'UNCHECKED': 0, 'WARN': 1, 'BLOCK': 2}
WARN_RULES = ('recent', 'single_version', 'no_readme', 'tiny', 'near_popular')
AFFIX_PREFIXES = ('python-', 'py-', 'js-', 'node-')
AFFIX_SUFFIXES = ('.js', '-js', 'js', '-sdk', '-python', '-py', '-node')
# import name -> distribution name, for registered import-name packages (near-miss + suggestion);
# other prefixed names (python-*, py*-) are found by the affix rule
IMPORT_ALIASES = {'pypi': {'sklearn': 'scikit-learn', 'pil': 'pillow', 'bs4': 'beautifulsoup4', 'dotenv': 'python-dotenv',
                           'jwt': 'pyjwt', 'docx': 'python-docx', 'serial': 'pyserial'}, 'npm': {}}


# ----------------------------------------------------------------------------------------------------------------
# configuration
@dataclass
class Config:
    model_cutoff: str | None = None   # YYYY-MM-DD: WARN if the first release is after this date
    recent_days: int = 180            # used when no model cutoff: WARN if first release within N days of `now`
    max_versions: int = 1             # WARN if number of versions <= this
    min_readme: int = 200             # WARN if README shorter than this (chars)
    max_files: int = 3                # WARN if published files <= this (npm fileCount; PyPI wheel payload + 1)
    max_edit: int = 2                 # WARN if within this Levenshtein distance of a popular package
    sim_min_len: int = 0              # skip the edit-distance check for names shorter than this (0 = never skip)
    sim_top: int = 0                  # compare only against the top-N of each popularity list (0 = whole list)
    affixes: bool = True              # WARN if the name differs from a popular one only by an affix
    suggest_edit: int = 2             # edit distance used for 'did you mean' on BLOCKed names (no false-WARN cost)
    popular_dl: int = 10000           # npm weekly downloads that count as popular
    disabled: tuple = ()              # WARN rules switched off
    min_rules: int = 2                # WARN only if at least this many WARN conditions fire (1 = proposal; 2 chosen after eval: false WARN on popular+established 7.6% -> 0%)
    mask_popular: bool = False        # evaluation only: ignore the package's own popularity-list entry
    now: str | None = None            # reference date (YYYY-MM-DD) for recency; default today (UTC)
    timeout: float = 6.0              # per HTTP request, seconds
    workers: int = 8
    ttl_hours: float = 24.0           # cache TTL for existing packages
    neg_ttl_hours: float = 1.0        # cache TTL for not-found / failed OSV lookups
    cache_path: str | None = DEFAULT_CACHE
    offline: bool = False             # never touch the network (cache + local indexes only)
    full_facts: bool = False          # fetch full metadata even for popular-list packages
    scores_path: str | None = None    # optional CSV eco,name,score from the auxiliary classifier
    lang: str = 'ko'

    def now_dt(self) -> dt.datetime:
        return _parse_date(self.now) if self.now else dt.datetime.now(dt.timezone.utc)

    def cutoff_dt(self) -> dt.datetime:
        if self.model_cutoff:
            return _parse_date(self.model_cutoff)
        return self.now_dt() - dt.timedelta(days=self.recent_days)


def _parse_date(s):
    if not s:
        return None
    if isinstance(s, dt.datetime):
        return s if s.tzinfo else s.replace(tzinfo=dt.timezone.utc)
    s = str(s).strip().replace('Z', '+00:00')
    try:
        d = dt.datetime.fromisoformat(s)
    except ValueError:
        try:
            d = dt.datetime.strptime(s[:10], '%Y-%m-%d')
        except ValueError:
            return None
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


# ----------------------------------------------------------------------------------------------------------------
# names
def pep503(n: str) -> str:
    return re.sub(r'[-_.]+', '-', n).lower()


def norm(eco: str, n: str) -> str:
    return pep503(n) if eco == 'pypi' else n.lower()


_CTRL = re.compile(r'[\x00-\x1f\x7f-\x9f‪-‮⁦-⁩]')


def clean(s, n=80) -> str:
    """Untrusted registry string -> safe one-line text (no terminal escapes / bidi controls)."""
    s = _CTRL.sub('', str(s))
    return s if len(s) <= n else s[:n - 1] + '…'


# ----------------------------------------------------------------------------------------------------------------
# command parsing
@dataclass
class Target:
    eco: str                  # 'npm' | 'pypi'
    name: str                 # package name as typed (no version / extras)
    spec: str                 # the raw token
    version: str | None       # exact pinned version, if any
    prefix: list              # command tokens to rebuild a suggestion ("npm install", "python3 -m pip install")
    segment: str              # the simple command this came from
    unchecked: str | None = None   # git | url | path | reqfile | invalid  -> not looked up
    runs: bool = False        # npx-style: the package is also executed


_OPS = {'&&', '||', ';', '|', '&', '|&', ';;', '(', ')', '{', '}', '!'}
_REDIR = {'>', '>>', '<', '<<', '<<<', '>&', '&>', '&>>', '<&', '>|', '<>'}
_WRAPPERS = {'sudo', 'time', 'nohup', 'command', 'exec', 'nice', 'doas', 'caffeinate', 'stdbuf'}
_SUDO_VALUE_OPTS = {'-u', '-g', '-C', '-D', '-h', '-p', '-r', '-t', '-U', '-T'}
NPM_INSTALL = {'install', 'i', 'add', 'in', 'ins', 'inst', 'insta', 'instal', 'isnt', 'isnta', 'isntal', 'isntall'}
PIP_VALUE_OPTS = {'-r', '--requirement', '-c', '--constraint', '-e', '--editable', '-i', '--index-url',
                  '--extra-index-url', '-f', '--find-links', '-t', '--target', '--prefix', '--root', '--src',
                  '--upgrade-strategy', '--platform', '--python-version', '--implementation', '--abi', '--only-binary',
                  '--no-binary', '--progress-bar', '--log', '--log-file', '--proxy', '--retries', '--timeout',
                  '--exists-action', '--trusted-host', '--cert', '--client-cert', '--cache-dir', '--report', '-C',
                  '--config-settings', '--global-option', '--install-option', '--python', '--root-user-action',
                  '--keyring-provider', '--use-feature', '--use-deprecated', '--hash', '-p', '--group', '--extra',
                  '--index', '--default-index', '--index-strategy', '-P', '--upgrade-package', '--resolution',
                  '--prerelease', '--exclude-newer', '--link-mode', '--directory', '--project', '--config-file',
                  '--color', '--python-platform', '--optional', '--package', '--script', '--rev', '--tag', '--branch',
                  '--bounds', '-m', '--marker', '-G', '-E', '--extras', '--source', '--markers', '--dev-group',
                  '--spec', '--suffix', '--pip-args', '-d', '-x'}
PIP_GLOBAL_VALUE_OPTS = {'--proxy', '--log', '--cache-dir', '--python', '--retries', '--timeout', '--exists-action',
                         '--trusted-host', '--cert', '--client-cert', '--use-feature', '--use-deprecated',
                         '--directory', '--project', '--config-file', '--color', '-C'}
NPM_VALUE_OPTS = {'--registry', '--prefix', '--cache', '--userconfig', '--globalconfig', '-w', '--workspace', '--tag',
                  '--omit', '--include', '--install-strategy', '--loglevel', '--before', '--otp', '--scope', '--cpu',
                  '--os', '--libc', '--cwd', '--network-timeout', '--modules-folder', '--cache-folder', '--mutex',
                  '--use-yarnrc', '--filter', '-F', '-C', '--dir', '--store-dir', '--reporter', '--backend', '-c',
                  '--config', '--cache-dir', '--node-options', '--call', '-p', '--package', '--shell', '--mode'}


def _tokenize(cmd: str):
    """Shell-ish tokens; operators/redirections are separate tokens. Returns None if unparsable."""
    lx = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lx.whitespace_split = True
    lx.commenters = ''
    try:
        return list(lx)
    except ValueError:            # unbalanced quotes
        try:
            return cmd.split()
        except Exception:
            return None


def split_simple_commands(cmd: str):
    """-> list of argv lists (one per simple command), across &&, ||, ;, |, & and newlines."""
    cmd = re.sub(r'\\\r?\n', ' ', cmd)
    out = []
    for line in cmd.splitlines():
        line = re.sub(r'(^|\s)#.*$', '', line)           # comments
        toks = _tokenize(line)
        if not toks:
            continue
        cur = []
        i = 0
        while i < len(toks):
            t = toks[i]
            if t in _OPS:
                if cur:
                    out.append(cur)
                cur = []
            elif t in _REDIR:
                if cur and re.fullmatch(r'\d+', cur[-1]):      # 2>/dev/null
                    cur.pop()
                i += 1                                       # skip the redirection target
            else:
                cur.append(t)
            i += 1
        if cur:
            out.append(cur)
    return out


def _strip_wrappers(argv):
    argv = list(argv)
    while argv:
        a = argv[0]
        if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', a):        # FOO=bar cmd
            argv.pop(0)
        elif a in _WRAPPERS or a == 'env':
            argv.pop(0)
            while argv and argv[0].startswith('-'):
                o = argv.pop(0)
                if a in ('sudo', 'doas') and o in _SUDO_VALUE_OPTS and argv:
                    argv.pop(0)
                if a == 'nice' and o == '-n' and argv:
                    argv.pop(0)
            if a == 'env':
                while argv and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', argv[0]):
                    argv.pop(0)
        else:
            break
    return argv


def _opt_split(tokens, value_opts):
    """Yield ('opt', name, value) / ('pos', token) while honouring options that take a value."""
    i, end_opts = 0, False
    while i < len(tokens):
        t = tokens[i]
        if end_opts or not t.startswith('-') or t == '-':
            yield ('pos', t, None)
        elif t == '--':
            end_opts = True
        elif t.startswith('--') and '=' in t:
            k, v = t.split('=', 1)
            yield ('opt', k, v)
        elif t in value_opts:
            v = tokens[i + 1] if i + 1 < len(tokens) else None
            yield ('opt', t, v)
            i += 1
        elif not t.startswith('--') and len(t) > 2 and t[:2] in value_opts:     # -rreq.txt, -ehttps://...
            yield ('opt', t[:2], t[2:])
        else:
            yield ('opt', t, None)
        i += 1


def _first_pos(tokens, value_opts):
    """Index of the first positional token (skipping options and their values)."""
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if not t.startswith('-'):
            return i
        if t in value_opts and '=' not in t:
            i += 1
        i += 1
    return None


_PY_NAME = re.compile(r'^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(\[[^\]]*\])?\s*(.*)$', re.S)
_NPM_NAME = re.compile(r'^(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9_][a-z0-9._~-]*$', re.I)


def _source_kind(t: str, eco: str):
    tl = t.lower()
    if tl.startswith(('git+', 'git://', 'git@', 'github:', 'gitlab:', 'bitbucket:', 'gist:', 'hg+', 'svn+', 'bzr+')) \
            or tl.endswith('.git') or 'github.com/' in tl or 'gitlab.com/' in tl:
        return 'git'
    if '://' in t:
        return 'url'
    if tl.startswith(('file:', './', '../', '/', '~', '.\\', 'link:', 'workspace:', 'portal:')) or t in ('.', '..') \
            or tl.endswith(('.whl', '.tar.gz', '.tgz', '.zip', '.tar.bz2', '.tar', '.egg')) or '\\' in t:
        return 'path'
    if eco == 'pypi' and '/' in t:
        return 'path'
    if eco == 'npm' and not t.startswith('@') and '/' in t.split('@')[0]:
        return 'git'                                          # user/repo GitHub shorthand
    return None


_EXACT_PY = re.compile(r'^===?\s*([A-Za-z0-9][A-Za-z0-9._+!-]*)\s*$')
_EXACT_NPM = re.compile(r'^=?v?(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)$')


def parse_pip_spec(tok: str):
    """'pkg[extra]>=1,<2; marker' -> (name, exact_version | None, unchecked_reason | None)."""
    t = tok.strip()
    k = _source_kind(t.split(';')[0].strip(), 'pypi')
    m = _PY_NAME.match(t)
    if m and m.group(3).lstrip().startswith('@'):              # name @ https://...
        return m.group(1), None, 'url'
    if k:
        return None, None, k
    if not m:
        return None, None, 'invalid'
    rest = m.group(3).split(';')[0].strip()
    if rest and not re.match(r'^(===|==|!=|~=|>=|<=|>|<|\(|,)', rest):
        return None, None, 'invalid'
    e = _EXACT_PY.match(rest) if rest and ',' not in rest and '*' not in rest else None
    return m.group(1), (e.group(1) if e else None), None


def parse_npm_spec(tok: str):
    """'@scope/name@1.2.3', 'name@^1', 'alias@npm:real@1' -> (name, exact_version | None, unchecked_reason | None)."""
    t = tok.strip()
    k = _source_kind(t, 'npm')
    if k:
        return None, None, k
    if t.startswith('@'):
        at = t.find('@', 1)
        name, ver = (t[:at], t[at + 1:]) if at > 0 else (t, None)
    else:
        name, _, ver = t.partition('@')
        ver = ver or None
    if ver and ver.startswith('npm:'):                         # alias@npm:real@version
        return parse_npm_spec(ver[4:])
    if ver and _source_kind(ver, 'npm') in ('git', 'url', 'path') and ('/' in ver or ':' in ver):
        return None, None, _source_kind(ver, 'npm')
    if not _NPM_NAME.match(name) or len(name) > 214:
        return None, None, 'invalid'
    e = _EXACT_NPM.match(ver) if ver else None
    return name, (e.group(1) if e else None), None


def _create_pkg(tok: str):
    """npm init / yarn create initializer -> package spec ('vite@latest' -> 'create-vite@latest')."""
    if _source_kind(tok, 'npm'):
        return tok
    if tok.startswith('@'):
        at = tok.find('@', 1)
        base, ver = (tok[:at], tok[at:]) if at > 0 else (tok, '')
        if '/' in base:
            scope, n = base.split('/', 1)
            return f'{scope}/create-{n}{ver}'
        return f'{base}/create{ver}'
    base, sep, ver = tok.partition('@')
    return f'create-{base}{sep}{ver}'


def read_requirements(path: str, cwd: str, depth=0, seen=None):
    """-> list of (spec_or_None, unchecked_reason_or_None, raw_line). Follows nested -r files."""
    seen = seen if seen is not None else set()
    full = os.path.normpath(os.path.join(cwd, os.path.expanduser(path)))
    if full in seen or depth > 5:
        return []
    seen.add(full)
    try:
        with open(full, encoding='utf-8', errors='replace') as f:
            text = f.read(2_000_000)
    except OSError:
        return [(None, 'reqfile', path)]
    out = []
    text = re.sub(r'\\\r?\n', ' ', text)
    for line in text.splitlines():
        line = re.sub(r'(^|\s)#.*$', '', line).strip()
        if not line:
            continue
        m = re.match(r'^(-r|--requirement|-c|--constraint|-e|--editable)(?:\s*=\s*|\s+|(?=\S))(.+)$', line)
        if m:
            opt, val = m.group(1), m.group(2).strip()
            if opt in ('-r', '--requirement'):
                out += read_requirements(val, os.path.dirname(full), depth + 1, seen)
            elif opt in ('-e', '--editable'):
                out.append((None, _source_kind(val, 'pypi') or 'path', val))
            continue
        if line.startswith('-'):
            continue                                             # --index-url etc.
        spec = re.split(r'\s+--?[A-Za-z]', line)[0].strip()      # drop per-requirement options (--hash=...)
        out.append((spec, None, line))
    return out


def parse_command(cmd: str, cwd: str | None = None):
    """Install command -> list of Target. Non-install commands give []."""
    cwd = cwd or os.getcwd()
    targets = []
    for argv in split_simple_commands(cmd):
        argv = _strip_wrappers(argv)
        if not argv:
            continue
        seg = shlex.join(argv)
        prog = os.path.basename(argv[0]).lower()
        if prog.endswith('.exe'):
            prog = prog[:-4]
        if prog == 'cd' and len(argv) > 1:
            cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(argv[1])))
            continue
        if prog in ('bash', 'sh', 'zsh', 'dash') and '-c' in argv[1:-1]:
            targets += parse_command(argv[argv.index('-c') + 1], cwd)
            continue
        targets += _parse_argv(argv, prog, seg, cwd)
    return targets


def _pip_targets(rest, prefix, seg, cwd, opts=PIP_VALUE_OPTS):
    out = []
    for kind, a, v in _opt_split(rest, opts):
        if kind == 'pos':
            out.append(_mk('pypi', a, prefix, seg))
        elif a in ('-r', '--requirement', '--requirements') and v:
            for spec, unc, raw in read_requirements(v, cwd):
                if unc:
                    out.append(Target('pypi', raw, raw, None, prefix, seg, unchecked=unc))
                else:
                    out.append(_mk('pypi', spec, prefix, seg))
        elif a in ('-e', '--editable') and v:
            out.append(Target('pypi', v, v, None, prefix, seg, unchecked=_source_kind(v, 'pypi') or 'path'))
        elif a in ('--with', '--from', '--spec') and v:
            out.append(_mk('pypi', v, prefix, seg, runs=True))
    return out


def _mk(eco, tok, prefix, seg, runs=False):
    name, ver, unc = (parse_pip_spec if eco == 'pypi' else parse_npm_spec)(tok)
    return Target(eco, name or tok, tok, ver, prefix, seg, unchecked=unc, runs=runs)


def _npm_positional(rest, prefix, seg, runs=False):
    return [_mk('npm', a, prefix, seg, runs) for kind, a, v in _opt_split(rest, NPM_VALUE_OPTS) if kind == 'pos']


def _npx_targets(rest, prefix, seg, eco='npm'):
    pk, pos = [], None
    i = 0
    while i < len(rest):
        t = rest[i]
        if t == '--':
            pos = i + 1 if i + 1 < len(rest) else None
            break
        if t in ('-p', '--package', '--from', '--with') and i + 1 < len(rest):
            pk.append(rest[i + 1]); i += 2; continue
        if t.startswith(('--package=', '--from=', '--with=')):
            pk.append(t.split('=', 1)[1]); i += 1; continue
        if t in ('-c', '--call'):
            return [_mk(eco, p, prefix, seg, True) for p in pk]
        if t.startswith('-'):
            i += 2 if (t in NPM_VALUE_OPTS or t in ('--python', '--index', '--index-url')) else 1
            continue
        pos = i
        break
    if pk:
        return [_mk(eco, p, prefix, seg, True) for p in pk]
    return [_mk(eco, rest[pos], prefix, seg, True)] if pos is not None and pos < len(rest) else []


def _parse_argv(argv, prog, seg, cwd):
    a = argv
    # ---- Python
    if re.fullmatch(r'pip(\d+(\.\d+)?)?', prog):
        i = _first_pos(a[1:], PIP_GLOBAL_VALUE_OPTS)
        if i is not None and a[1 + i] == 'install':
            return _pip_targets(a[2 + i:], a[:2 + i], seg, cwd)
        return []
    if re.fullmatch(r'(python|py|pypy)(\d+(\.\d+)?)?', prog) and '-m' in a:
        j = a.index('-m')
        if j + 1 < len(a) and re.fullmatch(r'pip(\d+(\.\d+)?)?', a[j + 1]):
            ts = _parse_argv(a[j + 1:], 'pip', seg, cwd)
            for t in ts:                      # keep "python3 -m pip install" as the suggestion prefix
                t.prefix = a[:j + 1] + t.prefix
            return ts
        if j + 1 < len(a) and a[j + 1] in ('uv', 'poetry', 'pipx', 'pipenv', 'pdm'):
            return _parse_argv(a[j + 1:], a[j + 1], seg, cwd)
        return []
    if prog == 'uv':
        i = _first_pos(a[1:], PIP_GLOBAL_VALUE_OPTS)
        if i is None:
            return []
        sub = a[1 + i:]
        if sub[:2] == ['pip', 'install']:
            return _pip_targets(sub[2:], a[:1 + i] + ['pip', 'install'], seg, cwd)
        if sub[:1] == ['add']:
            return _pip_targets(sub[1:], a[:1 + i] + ['add'], seg, cwd)
        if sub[:2] == ['tool', 'install']:
            return _pip_targets(sub[2:], a[:1 + i] + ['tool', 'install'], seg, cwd)
        if sub[:2] == ['tool', 'run']:
            return _npx_targets(sub[2:], ['uvx'], seg, 'pypi')
        return []
    if prog == 'uvx':
        return _npx_targets(a[1:], ['uvx'], seg, 'pypi')
    if prog in ('poetry', 'pdm') and len(a) > 1:
        i = _first_pos(a[1:], PIP_GLOBAL_VALUE_OPTS)
        if i is not None and a[1 + i] == 'add':
            out = []
            for t in _pip_targets(a[2 + i:], a[:2 + i], seg, cwd):
                if t.unchecked in ('invalid', 'url') and '@' in t.spec and '://' not in t.spec:   # poetry add pkg@^1.0
                    name, _, ver = t.spec.partition('@')
                    n2, v2, u2 = parse_pip_spec(name)
                    if not u2:
                        ex = re.fullmatch(r'=*\s*(\d[\w.+!-]*)', ver.strip())
                        t = Target('pypi', n2, t.spec, ex.group(1) if ex else None, t.prefix, seg)
                out.append(t)
            return out
        return []
    if prog in ('pipx', 'pipenv') and len(a) > 1:
        i = _first_pos(a[1:], PIP_GLOBAL_VALUE_OPTS)
        if i is not None and a[1 + i] == 'install':
            return _pip_targets(a[2 + i:], a[:2 + i], seg, cwd)
        if prog == 'pipx' and i is not None and a[1 + i] == 'run':
            return _npx_targets(a[2 + i:], a[:2 + i], seg, 'pypi')
        return []
    # ---- JavaScript
    if prog == 'npx' or prog == 'bunx':
        return _npx_targets(a[1:], [a[0]], seg)
    if prog in ('npm', 'pnpm', 'yarn', 'bun'):
        i = _first_pos(a[1:], NPM_VALUE_OPTS)
        if i is None:
            return []
        sub, rest, pre = a[1 + i], a[2 + i:], a[:2 + i]
        if prog == 'yarn' and sub == 'global' and rest[:1] == ['add']:
            sub, rest, pre = 'add', rest[1:], pre + ['add']
        if prog == 'npm' and sub in NPM_INSTALL or prog in ('pnpm', 'bun') and sub in ('add', 'install', 'i') \
                or prog == 'yarn' and sub == 'add':
            return _npm_positional(rest, pre, seg)
        if prog == 'npm' and sub in ('exec', 'x') or prog in ('pnpm', 'yarn') and sub == 'dlx' or prog == 'bun' and sub == 'x':
            return _npx_targets(rest, pre, seg)
        if sub in ('create',) or prog == 'npm' and sub in ('init', 'innit'):
            j = _first_pos(rest, NPM_VALUE_OPTS)
            if j is None:
                return []
            t = _mk('npm', _create_pkg(rest[j]), ['npx'], seg, runs=True)
            return [t]
        return []
    return []


# ----------------------------------------------------------------------------------------------------------------
# popularity lists + name similarity
def lev_within(a: str, b: str, k: int) -> int:
    """Levenshtein distance if <= k, else k + 1 (banded DP with early exit)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > k:
        return k + 1
    if a == b:
        return 0
    big = k + 1
    prev = [j if j <= k else big for j in range(lb + 1)]
    for i in range(1, la + 1):
        cur = [big] * (lb + 1)
        if i <= k:
            cur[0] = i
        lo, hi = max(1, i - k), min(lb, i + k)
        ca, best = a[i - 1], cur[0]
        for j in range(lo, hi + 1):
            v = prev[j - 1] + (ca != b[j - 1])
            if prev[j] + 1 < v:
                v = prev[j] + 1
            if cur[j - 1] + 1 < v:
                v = cur[j - 1] + 1
            cur[j] = v if v < big else big
            if v < best:
                best = v
        if best > k:
            return big
        prev = cur
    return min(prev[lb], big)


class Popular:
    """Rank-ordered popular package names per ecosystem (rank 1 = most downloaded)."""

    def __init__(self, lists: dict):
        self.rank, self.orig, self._by_len = {}, {}, {}
        for eco, names in lists.items():
            r, o = {}, {}
            for i, n in enumerate(names, 1):
                k = norm(eco, n)
                if k not in r:
                    r[k], o[k] = i, n
            self.rank[eco], self.orig[eco] = r, o

    @classmethod
    def load(cls, data_dir: str = DATA_DIR):
        lists = {}
        for eco in ('npm', 'pypi'):
            p = os.path.join(data_dir, f'popular_{eco}.txt')
            try:
                with open(p, encoding='utf-8') as f:
                    lists[eco] = [l.strip() for l in f if l.strip() and not l.startswith('#')]
            except OSError:
                lists[eco] = []
        return cls(lists)

    def rank_of(self, eco, name):
        return self.rank.get(eco, {}).get(norm(eco, name))

    def _bucket(self, eco):
        if eco not in self._by_len:
            b = {}
            for k, r in self.rank.get(eco, {}).items():
                b.setdefault(len(k), []).append((k, r))
            self._by_len[eco] = b
        return self._by_len[eco]

    def similar(self, eco: str, name: str, cfg: Config, edit=True):
        """Closest popular package: import alias > affix > edit distance (ties -> more popular)."""
        n, rk, o = norm(eco, name), self.rank.get(eco, {}), self.orig.get(eco, {})
        top = cfg.sim_top or 10 ** 9
        ok = lambda k: k != n and k in rk and rk[k] <= top
        al = IMPORT_ALIASES.get(eco, {}).get(n)
        if al and ok(al):
            return {'name': o[al], 'kind': 'alias', 'detail': None, 'rank': rk[al]}
        if cfg.affixes:
            cands = []
            for p in AFFIX_PREFIXES:
                p = norm(eco, p)
                if n.startswith(p) and len(n) - len(p) >= 3 and ok(n[len(p):]):
                    cands.append((rk[n[len(p):]], n[len(p):], p))
                if ok(p + n):
                    cands.append((rk[p + n], p + n, p))
            for s in AFFIX_SUFFIXES:
                s = norm(eco, s) if eco == 'pypi' else s
                if n.endswith(s) and len(n) - len(s) >= 3 and ok(n[:-len(s)]):
                    cands.append((rk[n[:-len(s)]], n[:-len(s)], s))
                if ok(n + s):
                    cands.append((rk[n + s], n + s, s))
            if cands:
                r, k, aff = min(cands)
                return {'name': o[k], 'kind': 'affix', 'detail': aff, 'rank': r}
        K = cfg.max_edit
        if not edit or K <= 0 or len(n) < cfg.sim_min_len:
            return None
        parts = [n[i * len(n) // (K + 1):(i + 1) * len(n) // (K + 1)] for i in range(K + 1)]
        best, buckets = None, self._bucket(eco)
        for L in range(len(n) - K, len(n) + K + 1):
            for k, r in buckets.get(L, ()):
                if r > top or k == n or not any(p in k for p in parts):
                    continue
                d = lev_within(n, k, K)
                if d <= K and (best is None or (d, r) < best[:2]):
                    best = (d, r, k)
        if best:
            return {'name': o[best[2]], 'kind': 'edit', 'detail': best[0], 'rank': best[1]}
        return None


# ----------------------------------------------------------------------------------------------------------------
# HTTP (registry + OSV responses are untrusted: capped sizes, no redirects to odd places matter, sanitised output)
class LookupError_(Exception):
    pass


def http_get(url, *, data=None, headers=None, timeout=6.0, maxb=40_000_000):
    h = {'User-Agent': UA, 'Accept-Encoding': 'gzip'}
    h.update(headers or {})
    last = None
    for attempt in range(2):
        req = urllib.request.Request(url, data=data, headers=h, method='POST' if data is not None else 'GET')
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                cl = r.headers.get('Content-Length')
                if cl and cl.isdigit() and int(cl) > maxb:
                    raise LookupError_('response too large')
                raw = r.read(maxb + 1)
                if len(raw) > maxb:
                    raise LookupError_('response too large')
                if (r.headers.get('Content-Encoding') or '').lower() == 'gzip':
                    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    raw = d.decompress(raw, maxb + 1)
                    if len(raw) > maxb or d.unconsumed_tail:
                        raise LookupError_('response too large')
                return r.status, raw
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return e.code, b''
            last = LookupError_(f'HTTP {e.code}')
            if e.code not in (429, 500, 502, 503, 504):
                break
        except LookupError_:
            raise
        except Exception as e:                     # URLError, timeout, connection reset, bad gzip ...
            last = LookupError_(clean(getattr(e, 'reason', None) or e, 60))
        if attempt == 0:
            time.sleep(0.5)
    raise last


def _json(b):
    try:
        d = json.loads(b)
        return d if isinstance(d, dict) else {}
    except (ValueError, UnicodeDecodeError):
        raise LookupError_('invalid JSON from registry')


def parse_npm_packument(d: dict) -> dict:
    vers = d.get('versions') if isinstance(d.get('versions'), dict) else {}
    t = d.get('time') if isinstance(d.get('time'), dict) else {}
    latest = (d.get('dist-tags') or {}).get('latest') if isinstance(d.get('dist-tags'), dict) else None
    if not vers:
        return {'exists': False, 'missing': 'unpublished' if 'unpublished' in t else 'not_found'}
    lv = vers.get(latest) if isinstance(vers.get(latest), dict) else {}
    readme = d.get('readme') if isinstance(d.get('readme'), str) else ''
    if not readme and isinstance(lv.get('readme'), str):
        readme = lv['readme']
    if 'No README data found' in readme[:80]:
        readme = ''
    times = [v for k, v in t.items() if k in vers and isinstance(v, str)]
    first = t.get('created') if isinstance(t.get('created'), str) else (min(times) if times else None)
    abbreviated = 'time' not in d and 'readme' not in d          # install-v1 metadata: README/dates unknown
    fc = (lv.get('dist') or {}).get('fileCount') if isinstance(lv.get('dist'), dict) else None
    placeholder = bool(latest and '-security' in str(latest)) or lv.get('description') == 'security holding package'
    return {'exists': True, 'latest': clean(latest, 40) if latest else None, 'placeholder': placeholder,
            'first': first, 'n_versions': len(vers), 'readme_len': None if abbreviated else len(readme.strip()),
            'file_count': fc if isinstance(fc, int) else None, 'deprecated': bool(lv.get('deprecated'))}


def parse_npm_latest(d: dict) -> dict:
    v = d.get('version')
    return {'exists': bool(v), 'latest': clean(v, 40) if v else None,
            'placeholder': bool(v and '-security' in str(v)) or d.get('description') == 'security holding package'}


def parse_pypi_json(d: dict) -> dict:
    info = d.get('info') if isinstance(d.get('info'), dict) else {}
    rel = d.get('releases')
    latest = info.get('version')
    n, first = None, None
    if isinstance(rel, dict):
        files = {v: fs for v, fs in rel.items() if isinstance(fs, list) and fs}
        n = len(files)
        ups = [f.get('upload_time_iso_8601') for fs in files.values() for f in fs
               if isinstance(f, dict) and isinstance(f.get('upload_time_iso_8601'), str)]
        first = min(ups) if ups else None
        if n == 0:
            return {'exists': False, 'missing': 'no_files', 'latest': clean(latest, 40) if latest else None}
    desc = info.get('description') if isinstance(info.get('description'), str) else ''
    if desc.strip().upper() == 'UNKNOWN':
        desc = ''
    urls = [u for u in (d.get('urls') or []) if isinstance(u, dict)]
    wh = sorted([u for u in urls if u.get('packagetype') == 'bdist_wheel' and isinstance(u.get('size'), int)
                 and str(u.get('url', '')).startswith('https://files.pythonhosted.org/')],
                key=lambda u: ('-none-any' not in str(u.get('filename')), u['size']))
    return {'exists': True, 'latest': clean(latest, 40) if latest else None, 'placeholder': False, 'first': first,
            'n_versions': n, 'readme_len': len(desc.strip()), 'file_count': None,
            '_wheel': [wh[0]['url'], wh[0]['size']] if wh else None}


def mal_record(v: dict, eco: str, name: str) -> dict:
    """OSV MAL-* vuln -> {'id', 'all', 'versions', 'ranges'} for version-aware matching."""
    rec = {'id': clean(v.get('id', '?'), 40), 'all': False, 'versions': [], 'ranges': []}
    matched = False
    for a in v.get('affected') or []:
        if not isinstance(a, dict):
            continue
        pn = (a.get('package') or {}).get('name')
        if pn and norm(eco, str(pn)) != norm(eco, name):
            continue
        matched = True
        vs = [str(x) for x in (a.get('versions') or [])][:5000]
        rs = a.get('ranges') or []
        rec['versions'] += vs
        for r in rs:
            intro = None
            for ev in (r.get('events') or []) if isinstance(r, dict) else []:
                if 'introduced' in ev:
                    intro = str(ev['introduced'])
                else:
                    kind = next((k for k in ('fixed', 'last_affected', 'limit') if k in ev), None)
                    if kind:
                        rec['ranges'].append([intro or '0', kind, str(ev[kind])])
                        intro = None
            if intro is not None:
                rec['ranges'].append([intro, None, None])
        if not vs and not rs:
            rec['all'] = True
    if not matched or any(r[0] == '0' and r[1] is None for r in rec['ranges']):
        rec['all'] = True
    return rec


def _vkey(v):
    m = re.match(r'^[vV=]*([0-9][0-9.]*)?(.*)$', str(v))
    nums = tuple(int(x) for x in (m.group(1) or '').split('.') if x.isdigit())
    pre = m.group(2) or ''
    return nums + (0,) * (8 - len(nums)), 0 if pre and not pre.startswith(('+', '.post', 'post')) else 1, pre


def mal_hits(recs, version):
    """-> (ids affecting `version`, ids affecting only other versions). version None = whole package."""
    hit, past = [], []
    for r in recs or []:
        aff = version is None or r.get('all') or version in r.get('versions', [])
        if not aff:
            vk = _vkey(version)
            for intro, kind, end in r.get('ranges', []):
                if vk >= _vkey(intro) and (end is None or (vk <= _vkey(end) if kind == 'last_affected' else vk < _vkey(end))):
                    aff = True
                    break
        (hit if aff else past).append(r['id'])
    return hit, past


# ----------------------------------------------------------------------------------------------------------------
# cache (json file, TTL; atomic replace so concurrent hook runs never corrupt it)
class Cache:
    def __init__(self, path, ttl_h, neg_ttl_h):
        self.path, self.ttl, self.neg = path, ttl_h * 3600, neg_ttl_h * 3600
        self.lock, self.data, self.new = threading.Lock(), {}, {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding='utf-8') as f:
                    self.data = json.load(f)
            except (OSError, ValueError):
                self.data = {}

    def get(self, key, stale_ok=False):
        e = self.data.get(key)
        if not e:
            return None
        f = e.get('f', {})
        ttl = self.ttl if f.get('exists') and f.get('mal') is not None else self.neg
        return f if stale_ok or time.time() - e.get('t', 0) <= ttl else None

    def put(self, key, facts):
        with self.lock:
            self.data[key] = self.new[key] = {'t': time.time(), 'f': facts}

    def save(self):
        if not self.path or not self.new:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            disk = {}
            if os.path.exists(self.path):
                try:
                    with open(self.path, encoding='utf-8') as f:
                        disk = json.load(f)
                except (OSError, ValueError):
                    disk = {}
            disk.update(self.new)
            cutoff = time.time() - 30 * 86400
            disk = {k: v for k, v in disk.items() if v.get('t', 0) >= cutoff}
            tmp = f'{self.path}.{os.getpid()}.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(disk, f)
            os.replace(tmp, self.path)
            self.new = {}
        except OSError:
            pass


# ----------------------------------------------------------------------------------------------------------------
# registry + OSV lookups
class Registry:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cache = Cache(None if cfg.cache_path in (None, '', 'none') else cfg.cache_path, cfg.ttl_hours, cfg.neg_ttl_hours)
        self.pool = cf.ThreadPoolExecutor(max(4, cfg.workers * 2))


    def osv(self, eco, name):
        body = json.dumps({'package': {'name': norm(eco, name) if eco == 'pypi' else name,
                                       'ecosystem': 'PyPI' if eco == 'pypi' else 'npm'}}).encode()
        st, b = http_get('https://api.osv.dev/v1/query', data=body, headers={'Content-Type': 'application/json'},
                         timeout=self.cfg.timeout, maxb=20_000_000)
        if st != 200:
            raise LookupError_(f'OSV HTTP {st}')
        return [mal_record(v, eco, name) for v in _json(b).get('vulns') or []
                if isinstance(v, dict) and str(v.get('id', '')).startswith('MAL-')]

    def _npm(self, name, lite):
        q = 'https://registry.npmjs.org/' + urllib.parse.quote(name, safe='@')
        if lite:
            st, b = http_get(q + '/latest', timeout=self.cfg.timeout, maxb=5_000_000)
            if st == 200:
                return parse_npm_latest(_json(b))
        dl = self.pool.submit(http_get, 'https://api.npmjs.org/downloads/point/last-week/' + urllib.parse.quote(name, safe='@'),
                              timeout=self.cfg.timeout, maxb=100_000)
        try:
            st, b = http_get(q, headers={'Accept': 'application/json'}, timeout=self.cfg.timeout, maxb=8_000_000)
        except LookupError_ as e:        # huge packument = hundreds of versions: abbreviated metadata is enough
            if 'too large' not in str(e):
                raise
            st, b = http_get(q, headers={'Accept': 'application/vnd.npm.install-v1+json'}, timeout=self.cfg.timeout)
        if st in (404, 410):
            f = {'exists': False, 'missing': 'not_found'}
        elif st == 200:
            f = parse_npm_packument(_json(b))
        else:
            raise LookupError_(f'npm HTTP {st}')
        if f.get('exists') and not f.get('placeholder'):
            try:
                s2, b2 = dl.result()
                n = _json(b2).get('downloads') if s2 == 200 else None
                f['weekly_dl'] = n if isinstance(n, int) else None
            except LookupError_:
                f['weekly_dl'] = None
        return f

    def _pypi(self, name, lite):
        st, b = http_get(f'https://pypi.org/pypi/{urllib.parse.quote(norm("pypi", name))}/json', timeout=self.cfg.timeout)
        if st in (404, 410):
            return {'exists': False, 'missing': 'not_found'}
        if st != 200:
            raise LookupError_(f'PyPI HTTP {st}')
        f = parse_pypi_json(_json(b))
        wh = f.pop('_wheel', None)
        if f.get('exists') and not lite and wh:
            f['file_count'] = self.wheel_file_count(*wh)
        return f

    def wheel_file_count(self, url, size):
        """Number of files in the latest wheel (incl. *.dist-info, as npm's fileCount includes package.json),
        read from the zip central directory with one HTTP Range request. Nothing is extracted or executed."""
        try:
            tail = min(int(size), 65536)
            st, b = http_get(url, headers={'Range': f'bytes=-{tail}', 'Accept-Encoding': 'identity'},
                             timeout=self.cfg.timeout, maxb=tail + 4096)
            names = [i.filename for i in zipfile.ZipFile(io.BytesIO(b)).infolist() if not i.is_dir()]
            return len(names)
        except Exception:
            return None

    def facts(self, eco, name, lite=False):
        key = f'{eco}:{norm(eco, name)}'
        c = self.cache.get(key, stale_ok=self.cfg.offline)
        if c and (lite or c.get('detail') == 'full' or not c.get('exists')):
            return dict(c, cached=True)
        if self.cfg.offline:
            return {'exists': None, 'error': 'offline and not in cache'}
        osv_f = self.pool.submit(self.osv, eco, name)
        try:
            f = (self._npm if eco == 'npm' else self._pypi)(name, lite)
        except LookupError_ as e:
            f = {'exists': None, 'error': str(e)}
        try:
            f['mal'] = osv_f.result()
        except LookupError_ as e:
            f['mal'], f['osv_error'] = None, str(e)
        f.update(detail='lite' if lite else 'full', fetched=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
        if f.get('exists') is not None:
            self.cache.put(key, f)
        return f


_MAL_IDX = {}


def mal_index(eco):
    """Offline fallback: known-malicious names {name: None (all versions) | [versions]} built by --build-index."""
    if eco not in _MAL_IDX:
        try:
            with open(os.path.join(DATA_DIR, f'malicious_{eco}.json'), encoding='utf-8') as f:
                _MAL_IDX[eco] = json.load(f)
        except (OSError, ValueError):
            _MAL_IDX[eco] = {}
    return _MAL_IDX[eco]


def load_scores(path):
    """Optional auxiliary classifier scores: CSV with columns eco,name,score."""
    if not path:
        return {}
    import csv
    out = {}
    try:
        with open(path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                try:
                    out[(r['eco'], norm(r['eco'], r['name']))] = float(r['score'])
                except (KeyError, ValueError):
                    pass
    except OSError:
        pass
    return out


# ----------------------------------------------------------------------------------------------------------------
# decision rules
class Guard:
    def __init__(self, cfg: Config | None = None, popular: Popular | None = None, fetch=None, scores=None):
        self.cfg = cfg or Config()
        self.popular = popular or Popular.load()
        self.registry = None if fetch else Registry(self.cfg)
        self.fetch = fetch or self.registry.facts               # fetch(eco, name, lite) -> facts dict
        self.scores = scores if scores is not None else load_scores(self.cfg.scores_path)
        self.score_fn = None                                    # optional hook: fn(target, facts) -> float | None

    def check_command(self, cmd: str, cwd: str | None = None) -> dict:
        t0 = time.perf_counter()
        res = self.check_targets(parse_command(cmd, cwd))
        v = max((r['verdict'] for r in res), key=ORDER.get) if res else 'PASS'
        return {'command': cmd, 'verdict': v, 'exit_code': EXIT[v], 'results': res,
                'elapsed_ms': round(1000 * (time.perf_counter() - t0), 1)}

    def _safe_fetch(self, eco, name, lite):
        try:
            return self.fetch(eco, name, lite)
        except Exception as e:                                   # never crash the guard on bad data
            return {'exists': None, 'error': clean(e, 80)}

    def check_targets(self, targets):
        look = {}
        with cf.ThreadPoolExecutor(max(1, self.cfg.workers)) as ex:
            for t in targets:
                if t.unchecked:
                    continue
                k = (t.eco, norm(t.eco, t.name))
                if k not in look:
                    lite = not (self.cfg.full_facts or self.cfg.mask_popular) and self.popular.rank_of(t.eco, t.name) is not None
                    look[k] = ex.submit(self._safe_fetch, t.eco, t.name, lite)
            out = [self.judge(t, None if t.unchecked else look[(t.eco, norm(t.eco, t.name))].result()) for t in targets]
        if self.registry:
            self.registry.cache.save()
        return out

    def warn_rules(self, eco, name, f):
        cfg, fired = self.cfg, []
        first = _parse_date(f.get('first'))
        if first and first > cfg.cutoff_dt():
            fired.append('recent')
        if f.get('n_versions') is not None and f['n_versions'] <= cfg.max_versions:
            fired.append('single_version')
        if f.get('readme_len') is not None and f['readme_len'] < cfg.min_readme:
            fired.append('no_readme')
        if f.get('file_count') is not None and f['file_count'] <= cfg.max_files:
            fired.append('tiny')
        sim = self.popular.similar(eco, name, cfg) if 'near_popular' not in cfg.disabled else None
        if sim:
            fired.append('near_popular')
        return [r for r in fired if r not in cfg.disabled], sim

    def judge(self, t: Target, f: dict | None) -> dict:
        cfg = self.cfg
        r = {'segment': t.segment, 'eco': t.eco, 'name': t.name, 'spec': t.spec, 'version': t.version, 'runs': t.runs,
             'verdict': None, 'rules': [], 'reasons': [], 'notes': [], 'facts': {}, 'suggestion': None, 'score': None}
        if t.unchecked:
            r.update(verdict='UNCHECKED', reasons=[{'code': 'unchecked_' + t.unchecked}])
            return r
        f = f or {'exists': None, 'error': 'no data'}
        r['facts'] = {k: v for k, v in f.items() if not k.startswith('_') and k != 'mal'}
        r['facts']['osv_mal_ids'] = [m['id'] for m in f.get('mal') or []]
        if f.get('exists') is None:
            r.update(verdict='UNCHECKED', reasons=[{'code': 'lookup_failed', 'args': {'err': clean(f.get('error', '?'), 80)}}])
            return r
        block = []
        if f['exists'] is False:
            block.append({'code': f.get('missing') or 'not_found'})
        ver = t.version or (f.get('latest') if f['exists'] and not f.get('placeholder') else None)
        hit, past = mal_hits(f.get('mal'), ver)
        if hit:
            block.append({'code': 'osv_mal', 'args': {'ids': hit}})
        if f.get('mal') is None:                                  # OSV unavailable: offline index fallback
            idx = mal_index(t.eco)
            k = norm(t.eco, t.name)
            if k in idx and (idx[k] is None or ver is None or ver in idx[k]):
                block.append({'code': 'mal_index'})
            r['notes'].append({'code': 'osv_unavailable'})
        if f.get('placeholder'):
            block.append({'code': 'placeholder', 'args': {'version': f.get('latest') or '0.0.1-security'}})
        if past:
            r['notes'].append({'code': 'past_mal', 'args': {'ids': past, 'version': ver}})
        if block:
            r.update(verdict='BLOCK', reasons=block, rules=[b['code'] for b in block])
            own = self.popular.rank_of(t.eco, t.name)
            if own is None:
                sim = self.popular.similar(t.eco, t.name, Config(**{**asdict(cfg), 'max_edit': max(cfg.max_edit, cfg.suggest_edit),
                                                                    'sim_min_len': 0, 'affixes': True}))
            elif t.version and hit and f['exists'] and not f.get('placeholder') and f.get('latest') \
                    and not mal_hits(f.get('mal'), f['latest'])[0]:    # popular pkg, only the pinned version is bad
                sim = {'name': t.name, 'kind': 'unpin', 'detail': f['latest'], 'rank': own}
            else:
                sim = None
        else:
            rank = None if cfg.mask_popular else self.popular.rank_of(t.eco, t.name)
            dl = f.get('weekly_dl')
            sim = None
            if rank:
                r.update(verdict='PASS', reasons=[{'code': 'popular_list', 'args': {'rank': rank}}])
            elif t.eco == 'npm' and isinstance(dl, int) and dl >= cfg.popular_dl:
                r.update(verdict='PASS', reasons=[{'code': 'downloads', 'args': {'n': dl}}])
            else:
                fired, sim = self.warn_rules(t.eco, t.name, f)
                if fired and len(fired) >= cfg.min_rules:
                    r.update(verdict='WARN', rules=fired, reasons=[{'code': x} for x in fired])
                else:
                    r.update(verdict='PASS', reasons=[{'code': 'established'}], rules_below_min=fired)
                    sim = None
        if sim:
            r['suggestion'] = dict(sim, command=shlex.join([str(x) for x in t.prefix] + [sim['name']]))
        s = self.scores.get((t.eco, norm(t.eco, t.name)))
        if s is None and self.score_fn:
            try:
                s = self.score_fn(t, f)
            except Exception:
                s = None
        r['score'] = s
        return r


# ----------------------------------------------------------------------------------------------------------------
# rendering
MSG = {
    'ko': {'BLOCK': '차단', 'WARN': '경고', 'PASS': '통과', 'UNCHECKED': '미확인',
           'not_found': '존재하지 않는 패키지입니다({reg}). AI가 이름을 지어냈을 수 있습니다.',
           'no_files': '{reg}에 이름만 있고 설치 가능한 파일이 없습니다(이름 선점 의심).',
           'unpublished': '{reg}에서 게시 취소(unpublish)된 패키지입니다.',
           'osv_mal': 'OSV 악성 패키지 기록 {ids}',
           'mal_index': '알려진 악성 패키지 목록에 있습니다(오프라인 인덱스)',
           'placeholder': 'npm 보안 placeholder {version}만 남아 있습니다',
           'first': '첫 배포 {d}', 'after_cutoff': '모델 출시일 {d} 이후', 'within_days': '최근 {n}일 이내',
           'versions': '버전 {n}개', 'no_readme': 'README 없음', 'short_readme': 'README {n}자',
           'files_pj': '파일: package.json뿐', 'files_n': '파일 {n}개',
           'affix': "인기 패키지 '{p}'와 '{a}'만 다릅니다", 'edit': "인기 패키지 '{p}'와 철자가 {d}글자 다릅니다",
           'alias': "'{n}'은(는) import 이름입니다. 설치할 패키지는 '{p}'입니다",
           'score': '분류기 점수 {s:.2f} (보조 지표)', 'suggest': '→ 혹시 이 패키지인가요? {cmd}',
           'popular_list': '인기 패키지({reg} 상위 {rank}위)', 'downloads': '주간 다운로드 {n:,}회',
           'established': '의심 조건 없음', 'established_facts': '의심 조건 없음 (첫 배포 {d}, 버전 {n}개)',
           'unchecked_git': 'git 저장소는 검사하지 않습니다', 'unchecked_url': 'URL은 검사하지 않습니다',
           'unchecked_path': '로컬 경로/파일은 검사하지 않습니다', 'unchecked_reqfile': 'requirements 파일을 읽을 수 없습니다',
           'unchecked_invalid': '패키지 이름 형식이 아닙니다', 'lookup_failed': '레지스트리 조회 실패: {err}',
           'past_mal': '참고: 과거 악성 버전 기록 {ids} (설치될 버전 {version}에는 해당 없음)',
           'osv_unavailable': '참고: OSV 조회 실패, 오프라인 인덱스만 확인했습니다',
           'runs': '(설치 후 바로 실행됩니다)', 'summary': '요약: {parts} → 종료 코드 {code}',
           'none': '설치 명령을 찾지 못했습니다.', 'exec_block': '차단된 패키지가 있어 실행하지 않습니다.',
           'exec_ask': '경고가 있습니다. 그래도 설치할까요? [y/N] ', 'exec_skip': '실행하지 않았습니다.',
           'exec_run': '실행: {cmd}'},
    'en': {'BLOCK': 'BLOCK', 'WARN': 'WARN', 'PASS': 'PASS', 'UNCHECKED': 'UNCHECKED',
           'not_found': 'package does not exist on {reg}. The AI may have made up this name.',
           'no_files': 'name is registered on {reg} but has no installable files (possible name squatting)',
           'unpublished': 'package was unpublished from {reg}',
           'osv_mal': 'OSV malicious record {ids}',
           'mal_index': 'listed in the known-malicious index (offline)',
           'placeholder': 'only npm placeholder {version} remains',
           'first': 'first release {d}', 'after_cutoff': 'after model cutoff {d}', 'within_days': 'within the last {n} days',
           'versions': '{n} version', 'no_readme': 'no README', 'short_readme': 'README only {n} chars',
           'files_pj': 'files: package.json only', 'files_n': 'files: {n}',
           'affix': "differs from popular package '{p}' only by '{a}'",
           'edit': "name is {d} edit(s) away from popular package '{p}'",
           'alias': "'{n}' is an import name; the package is '{p}'",
           'score': 'classifier score {s:.2f} (auxiliary)', 'suggest': '→ did you mean: {cmd}',
           'popular_list': 'popular ({reg} top list #{rank})', 'downloads': '{n:,} weekly downloads',
           'established': 'nothing suspicious', 'established_facts': 'nothing suspicious (first release {d}, {n} versions)',
           'unchecked_git': 'git source not checked', 'unchecked_url': 'URL not checked',
           'unchecked_path': 'local path/file not checked', 'unchecked_reqfile': 'cannot read requirements file',
           'unchecked_invalid': 'not a valid package name', 'lookup_failed': 'registry lookup failed: {err}',
           'past_mal': 'note: past malicious versions {ids} (not the version to be installed, {version})',
           'osv_unavailable': 'note: OSV lookup failed; checked the offline index only',
           'runs': '(executed right after install)', 'summary': 'summary: {parts} -> exit code {code}',
           'none': 'No install command found.', 'exec_block': 'Not running: a package was blocked.',
           'exec_ask': 'There are warnings. Install anyway? [y/N] ', 'exec_skip': 'Not run.',
           'exec_run': 'running: {cmd}'},
}
COLORS = {'BLOCK': '\033[1;31m', 'WARN': '\033[1;33m', 'PASS': '\033[32m', 'UNCHECKED': '\033[36m'}


def _ym(s):
    d = _parse_date(s)
    return d.strftime('%Y-%m') if d else '?'


def _reg(eco):
    return 'npm' if eco == 'npm' else 'PyPI'


def reason_lines(r: dict, lang='ko', cfg: Config | None = None) -> list:
    """Human-readable evidence lines for one result (without the header)."""
    M, f, cfg = MSG[lang], r.get('facts') or {}, cfg or Config()
    v, lines = r['verdict'], []
    fmt = lambda code, **kw: M[code].format(reg=_reg(r['eco']), **kw)
    if v == 'BLOCK':
        parts = []
        for x in r['reasons']:
            a = x.get('args') or {}
            if x['code'] == 'osv_mal':
                parts.append(fmt('osv_mal', ids=', '.join(clean(i, 40) for i in a['ids'])))
            elif x['code'] == 'placeholder':
                parts.append(fmt('placeholder', version=clean(a.get('version'), 40)))
            else:
                parts.append(fmt(x['code']))
        lines.append('; '.join(parts))
    elif v == 'WARN':
        rules, parts = set(r['rules']), []
        if f.get('first'):
            p = fmt('first', d=_ym(f['first']))
            if 'recent' in rules:
                p += ' (' + (fmt('after_cutoff', d=cfg.model_cutoff) if cfg.model_cutoff else fmt('within_days', n=cfg.recent_days)) + ')'
            parts.append(p)
        if 'single_version' in rules:
            parts.append(fmt('versions', n=f.get('n_versions')))
        if 'no_readme' in rules:
            parts.append(fmt('no_readme') if not f.get('readme_len') else fmt('short_readme', n=f['readme_len']))
        if 'tiny' in rules:
            parts.append(fmt('files_pj') if r['eco'] == 'npm' and f.get('file_count') == 1 else fmt('files_n', n=f.get('file_count')))
        if parts:
            lines.append(', '.join(parts))
        s = r.get('suggestion')
        if 'near_popular' in rules and s:
            if s['kind'] == 'affix':
                lines.append(fmt('affix', p=clean(s['name']), a=s['detail']))
            elif s['kind'] == 'alias':
                lines.append(fmt('alias', n=clean(r['name']), p=clean(s['name'])))
            else:
                lines.append(fmt('edit', p=clean(s['name']), d=s['detail']))
        if r.get('score') is not None:
            lines.append(fmt('score', s=r['score']))
    elif v == 'UNCHECKED':
        x = r['reasons'][0]
        lines.append(fmt(x['code'], **(x.get('args') or {})))
    else:
        x = r['reasons'][0]
        a = x.get('args') or {}
        if x['code'] == 'established' and f.get('first') and f.get('n_versions'):
            lines.append(fmt('established_facts', d=_ym(f['first']), n=f['n_versions']))
        else:
            lines.append(fmt(x['code'], **a))
    for nt in r.get('notes') or []:
        a = dict(nt.get('args') or {})
        if 'ids' in a:
            a['ids'] = ', '.join(clean(i, 40) for i in a['ids'])
        lines.append(fmt(nt['code'], **a))
    if v in ('BLOCK', 'WARN') and r.get('suggestion'):
        lines.append(M['suggest'].format(cmd=clean(r['suggestion']['command'], 120)))
    return lines


def render_text(rep: dict, lang='ko', color=False, cfg: Config | None = None) -> str:
    M, out, seg = MSG[lang], [], None
    if not rep['results']:
        return M['none']
    for r in rep['results']:
        if r['segment'] != seg:
            seg = r['segment']
            out.append(f'$ {clean(seg, 300)}')
        v = r['verdict']
        name = clean(r['spec'] if v == 'UNCHECKED' else r['name'], 100)
        if r.get('version') and v != 'UNCHECKED':
            name += ('==' if r['eco'] == 'pypi' else '@') + clean(r['version'], 40)
        lab = f'[{M[v]}]'
        if color:
            lab = f'{COLORS[v]}{lab}\033[0m'
        lines = reason_lines(r, lang, cfg)
        if v in ('PASS', 'UNCHECKED'):
            out.append(f'{lab} {name} — {lines[0]}')
            out += [f'  · {l}' for l in lines[1:]]
        else:
            out.append(f'{lab} {name}' + (f' {M["runs"]}' if r.get('runs') else ''))
            out += [f'  {l}' if l.startswith('→') else f'  · {l}' for l in lines]
    if len(rep['results']) > 1:
        cnt = {}
        for r in rep['results']:
            cnt[r['verdict']] = cnt.get(r['verdict'], 0) + 1
        parts = ' · '.join(f'{M[k]} {cnt[k]}' for k in ('BLOCK', 'WARN', 'UNCHECKED', 'PASS') if k in cnt)
        out.append(M['summary'].format(parts=parts, code=rep['exit_code']))
    return '\n'.join(out)


def to_json(rep: dict, lang='ko', cfg: Config | None = None) -> dict:
    d = dict(rep)
    d['results'] = [dict(r, text=reason_lines(r, lang, cfg)) for r in rep['results']]
    return d


# ----------------------------------------------------------------------------------------------------------------
# CLI
def build_parser():
    p = argparse.ArgumentParser(prog='slopguard', description='Pre-install guard against slopsquatting (metadata only).',
                                epilog='Exit codes: 0 PASS, 1 WARN, 2 BLOCK. Quote chained commands: slopguard "npm i a && pip install b"')
    p.add_argument('command', nargs=argparse.REMAINDER, help='install command to check')
    p.add_argument('--json', action='store_true', help='machine-readable output')
    p.add_argument('--lang', choices=['ko', 'en'], default=os.environ.get('SLOPGUARD_LANG', 'ko'))
    m = p.add_mutually_exclusive_group()
    m.add_argument('--dry-run', action='store_true', default=True, help='only report, never execute (default)')
    m.add_argument('--exec', action='store_true', help='run the command on PASS, or after an explicit y on WARN; never on BLOCK')
    p.add_argument('--model-cutoff', metavar='DATE', default=os.environ.get('SLOPGUARD_MODEL_CUTOFF'),
                   help="WARN if first release is after the coding model's release date (YYYY-MM-DD)")
    p.add_argument('--recent-days', type=int, default=180, help='without --model-cutoff: WARN if first release within N days')
    p.add_argument('--max-versions', type=int, default=1)
    p.add_argument('--min-readme', type=int, default=200)
    p.add_argument('--max-files', type=int, default=3)
    p.add_argument('--max-edit', type=int, default=2)
    p.add_argument('--sim-min-len', type=int, default=0, help='skip edit-distance rule for shorter names')
    p.add_argument('--sim-top', type=int, default=0, help='compare names only against the top-N popular packages (0 = all)')
    p.add_argument('--no-affix', action='store_true', help='disable the affix (.js, -js, py-, ...) rule')
    p.add_argument('--popular-dl', type=int, default=10000, help='npm weekly downloads counted as popular')
    p.add_argument('--disable', action='append', default=[], choices=WARN_RULES, help='switch off a WARN rule (repeatable)')
    p.add_argument('--min-rules', type=int, default=2, help='WARN only if at least N conditions fire (1 = original proposal rule)')
    p.add_argument('--now', metavar='DATE', help='reference date for recency (default: today)')
    p.add_argument('--timeout', type=float, default=6.0)
    p.add_argument('--cache', default=DEFAULT_CACHE, help="cache file ('none' to disable)")
    p.add_argument('--ttl-hours', type=float, default=24.0)
    p.add_argument('--offline', action='store_true', help='cache + local indexes only, no network')
    p.add_argument('--scores', default=os.environ.get('SLOPGUARD_SCORES'), help='optional classifier scores CSV (eco,name,score)')
    p.add_argument('--cwd', help='directory for relative requirements files')
    p.add_argument('--no-color', action='store_true')
    p.add_argument('--build-index', metavar='META_DIR', help='build the offline malicious-name index from Datadog manifests and exit')
    p.add_argument('--version', action='version', version=f'slopguard {__version__}')
    return p


def config_from_args(a) -> Config:
    return Config(model_cutoff=a.model_cutoff, recent_days=a.recent_days, max_versions=a.max_versions,
                  min_readme=a.min_readme, max_files=a.max_files, max_edit=a.max_edit, sim_min_len=a.sim_min_len,
                  sim_top=a.sim_top, affixes=not a.no_affix, popular_dl=a.popular_dl, disabled=tuple(a.disable),
                  min_rules=a.min_rules,
                  now=a.now, timeout=a.timeout, cache_path=a.cache, ttl_hours=a.ttl_hours, offline=a.offline,
                  scores_path=a.scores, lang=a.lang)


def command_string(tokens) -> str:
    if len(tokens) == 1:
        return tokens[0]
    return ' '.join(t if t in _OPS or t in _REDIR else shlex.quote(t) for t in tokens)


def build_index(meta_dir):
    os.makedirs(DATA_DIR, exist_ok=True)
    for eco in ('npm', 'pypi'):
        with open(os.path.join(meta_dir, f'dd_manifest_{eco}.json'), encoding='utf-8') as f:
            man = json.load(f)
        idx = {norm(eco, k): (v if isinstance(v, list) else None) for k, v in man.items()}
        with open(os.path.join(DATA_DIR, f'malicious_{eco}.json'), 'w', encoding='utf-8') as f:
            json.dump(idx, f, separators=(',', ':'))
        print(f'{eco}: {len(idx)} names -> {DATA_DIR}/malicious_{eco}.json')


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.build_index:
        build_index(a.build_index)
        return 0
    if not a.command:
        build_parser().print_usage(sys.stderr)
        return 0
    cfg = config_from_args(a)
    cmd = command_string(a.command)
    g = Guard(cfg)
    rep = g.check_command(cmd, cwd=a.cwd)
    if a.json:
        print(json.dumps(to_json(rep, a.lang, cfg), ensure_ascii=False, indent=2))
    else:
        color = not a.no_color and sys.stdout.isatty() and 'NO_COLOR' not in os.environ
        print(render_text(rep, a.lang, color, cfg))
    code = rep['exit_code']
    if not a.exec or not rep['results']:
        return code
    M = MSG[a.lang]
    if rep['verdict'] == 'BLOCK':
        print(M['exec_block'], file=sys.stderr)
        return code
    if rep['verdict'] in ('WARN', 'UNCHECKED'):
        try:
            ans = input(M['exec_ask']) if sys.stdin.isatty() else ''
        except EOFError:
            ans = ''
        if ans.strip().lower() not in ('y', 'yes'):
            print(M['exec_skip'], file=sys.stderr)
            return code
    print(M['exec_run'].format(cmd=cmd), file=sys.stderr)
    return subprocess.call(cmd, shell=True, cwd=a.cwd)


if __name__ == '__main__':
    sys.exit(main())
