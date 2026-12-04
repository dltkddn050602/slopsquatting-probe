"""Unit tests for slopguard + hook (no network: registry facts are injected).
Run:  python3 -m unittest -v slop/guard/test_slopguard.py"""
import io
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slopguard as sg  # noqa: E402
import hook  # noqa: E402

POP = sg.Popular({'npm': ['chalk', 'debug', 'react', 'lodash', 'express', 'howler', 'axios', 'react-dom', '@babel/core'],
                  'pypi': ['requests', 'numpy', 'python-dotenv', 'scikit-learn', 'flask', 'pyyaml']})
NOW = '2026-12-01'
FACTS = {
    ('npm', 'howler.js'): {'exists': True, 'latest': '2.1.2', 'first': '2025-04-15T16:20:26.723Z', 'n_versions': 1,
                           'readme_len': 0, 'file_count': 1, 'weekly_dl': 40, 'mal': []},
    ('npm', 'checksum-validator'): {'exists': True, 'latest': '0.0.1-security', 'placeholder': True,
                                    'first': '2017-10-28T21:56:27Z', 'n_versions': 1, 'readme_len': 328,
                                    'mal': [{'id': 'MAL-2025-16887', 'all': True, 'versions': [], 'ranges': [['0', None, None]]}]},
    ('npm', 'chalk'): {'exists': True, 'latest': '5.6.2', 'mal': [{'id': 'MAL-2025-46969', 'all': False, 'versions': ['5.6.1'], 'ranges': []}]},
    ('npm', 'react'): {'exists': True, 'latest': '19.0.0', 'mal': []},
    ('npm', 'expresss'): {'exists': False, 'missing': 'not_found', 'mal': []},
    ('npm', 'left-pad'): {'exists': True, 'latest': '1.3.0', 'first': '2014-03-01T00:00:00Z', 'n_versions': 11,
                          'readme_len': 900, 'file_count': 6, 'weekly_dl': 2_000_000, 'mal': []},
    ('npm', 'quiet-old-lib'): {'exists': True, 'latest': '2.0.0', 'first': '2016-01-01T00:00:00Z', 'n_versions': 14,
                               'readme_len': 3000, 'file_count': 12, 'weekly_dl': 300, 'mal': []},
    ('npm', 'fresh-lib'): {'exists': True, 'latest': '1.0.3', 'first': '2026-10-01T00:00:00Z', 'n_versions': 4,
                           'readme_len': 3000, 'file_count': 12, 'weekly_dl': 30, 'mal': []},
    ('pypi', 'sklearn'): {'exists': False, 'missing': 'not_found', 'mal': []},          # mocked
    ('pypi', 'requests'): {'exists': True, 'latest': '2.32.3', 'mal': []},
    ('pypi', 'claimed-name'): {'exists': False, 'missing': 'no_files', 'mal': []},
    ('pypi', 'net-down'): {'exists': None, 'error': 'timed out'},
}
CALLS = []


def fake_fetch(eco, name, lite):
    CALLS.append((eco, name, lite))
    return dict(FACTS.get((eco, sg.norm(eco, name)), {'exists': False, 'missing': 'not_found', 'mal': []}))


def guard(**kw):
    kw.setdefault('now', NOW)
    kw.setdefault('cache_path', None)
    return sg.Guard(sg.Config(**kw), popular=POP, fetch=fake_fetch, scores={})


def names(cmd, cwd=None):
    return [(t.eco, t.name, t.version, t.unchecked) for t in sg.parse_command(cmd, cwd)]


class TestParse(unittest.TestCase):
    def test_pip_variants(self):
        self.assertEqual(names('pip install requests'), [('pypi', 'requests', None, None)])
        self.assertEqual(names('pip3 install -U "requests[socks]>=2.31,<3" numpy==1.26.4'),
                         [('pypi', 'requests', None, None), ('pypi', 'numpy', '1.26.4', None)])
        ts = sg.parse_command('python -m pip install --user flask')
        self.assertEqual([(t.name, t.prefix) for t in ts], [('flask', ['python', '-m', 'pip', 'install'])])
        self.assertEqual(names('python3.11 -m pip install -i https://example.org/simple --no-cache-dir pkg-a'),
                         [('pypi', 'pkg-a', None, None)])
        self.assertEqual(names('pip --disable-pip-version-check install -q Flask_Login'), [('pypi', 'Flask_Login', None, None)])
        self.assertEqual(names("pip install 'pkg-b ; python_version < \"3.8\"'"), [('pypi', 'pkg-b', None, None)])
        self.assertEqual(names('pipx install black && pipenv install django'),
                         [('pypi', 'black', None, None), ('pypi', 'django', None, None)])

    def test_uv_poetry(self):
        self.assertEqual(names('uv pip install httpx'), [('pypi', 'httpx', None, None)])
        self.assertEqual(names("uv add 'fastapi[standard]' --dev"), [('pypi', 'fastapi', None, None)])
        self.assertEqual(names('uv add --group test pytest'), [('pypi', 'pytest', None, None)])
        self.assertEqual(names('poetry add pendulum@^2.0.5 --group dev'), [('pypi', 'pendulum', None, None)])
        self.assertEqual(names('poetry add requests==2.31.0'), [('pypi', 'requests', '2.31.0', None)])
        ts = sg.parse_command('uvx ruff check .')
        self.assertEqual([(t.name, t.runs) for t in ts], [('ruff', True)])

    def test_requirements_file(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'sub'))
            with open(os.path.join(d, 'requirements.txt'), 'w') as f:
                f.write('# comment\nrequests>=2.0  # trailing\n\nnumpy==1.26.4 \\\n  --hash=sha256:abc\n'
                        '-r sub/more.txt\n-e .\n--index-url https://example.org/simple\n'
                        'git+https://github.com/psf/requests\nflask[async] ; python_version>"3.8"\n')
            with open(os.path.join(d, 'sub', 'more.txt'), 'w') as f:
                f.write('pyyaml\n')
            got = names('pip install -r requirements.txt', cwd=d)
            self.assertEqual(got, [('pypi', 'requests', None, None), ('pypi', 'numpy', '1.26.4', None),
                                   ('pypi', 'pyyaml', None, None), ('pypi', '.', None, 'path'),
                                   ('pypi', 'git+https://github.com/psf/requests', None, 'git'),
                                   ('pypi', 'flask', None, None)])
            self.assertEqual(names(f'cd {d} && uv add -r requirements.txt')[0], ('pypi', 'requests', None, None))
            self.assertEqual(names('pip install -r nope.txt', cwd=d), [('pypi', 'nope.txt', None, 'reqfile')])

    def test_js_installers(self):
        self.assertEqual(names('npm install react react-dom'), [('npm', 'react', None, None), ('npm', 'react-dom', None, None)])
        self.assertEqual(names('npm i -D @types/node typescript@5.4.2 --registry https://r.example.org'),
                         [('npm', '@types/node', None, None), ('npm', 'typescript', '5.4.2', None)])
        self.assertEqual(names('npm add lodash@^4'), [('npm', 'lodash', None, None)])
        self.assertEqual(names('npm i @babel/core@7.24.0'), [('npm', '@babel/core', '7.24.0', None)])
        self.assertEqual(names('npm i my-react@npm:react@18.2.0'), [('npm', 'react', '18.2.0', None)])
        self.assertEqual(names('yarn add axios && yarn global add serve'), [('npm', 'axios', None, None), ('npm', 'serve', None, None)])
        self.assertEqual(names('pnpm add -D vitest && bun add hono'), [('npm', 'vitest', None, None), ('npm', 'hono', None, None)])
        self.assertEqual(names('npm --prefix web install axios'), [('npm', 'axios', None, None)])

    def test_npx_and_create(self):
        ts = sg.parse_command('npx create-react-app my-app')
        self.assertEqual([(t.name, t.runs) for t in ts], [('create-react-app', True)])
        self.assertEqual(names('npx -y cowsay@1.5.0 hello'), [('npm', 'cowsay', '1.5.0', None)])
        self.assertEqual(names('npx -p typescript -p ts-node tsc'), [('npm', 'typescript', None, None), ('npm', 'ts-node', None, None)])
        self.assertEqual(names('npm exec -- prettier --write .'), [('npm', 'prettier', None, None)])
        self.assertEqual(names('npm create vite@latest my-app'), [('npm', 'create-vite', None, None)])
        self.assertEqual(names('npm init @eslint/config'), [('npm', '@eslint/create-config', None, None)])
        self.assertEqual(names('pnpm dlx degit x/y'), [('npm', 'degit', None, None)])

    def test_unchecked_sources(self):
        for cmd, why in [('npm install git+https://github.com/a/b.git', 'git'), ('npm i user/repo', 'git'),
                         ('npm i github:user/repo', 'git'), ('npm i ./local-pkg', 'path'), ('npm i ../x.tgz', 'path'),
                         ('npm i https://example.org/y.tgz', 'url'), ('pip install ./dist/p-1.0-py3-none-any.whl', 'path'),
                         ('pip install git+https://github.com/a/b', 'git'), ('pip install https://example.org/y.tar.gz', 'url'),
                         ('pip install -e .', 'path'), ('pip install "pkg @ https://example.org/y.whl"', 'url'),
                         ('pip install .', 'path')]:
            got = names(cmd)
            self.assertEqual(len(got), 1, cmd)
            self.assertEqual(got[0][3], why, cmd)

    def test_not_install(self):
        for cmd in ['npm test', 'npm run build', 'npm install', 'npm ci', 'pip list', 'pip install', 'echo npm install x',
                    'git commit -m "npm install foo"', 'python script.py', 'uv run main.py', 'yarn', 'ls -la']:
            self.assertEqual(names(cmd), [], cmd)

    def test_chains_wrappers_redirects(self):
        self.assertEqual(names('cd web && npm install axios; pip install flask || true'),
                         [('npm', 'axios', None, None), ('pypi', 'flask', None, None)])
        self.assertEqual(names('sudo -H pip install requests'), [('pypi', 'requests', None, None)])
        self.assertEqual(names('FOO=1 BAR=2 npm i react'), [('npm', 'react', None, None)])
        self.assertEqual(names('env CI=1 npm i react'), [('npm', 'react', None, None)])
        self.assertEqual(names('pip install requests 2>/dev/null | tail -1'), [('pypi', 'requests', None, None)])
        self.assertEqual(names('pip install requests>=2.0'), [('pypi', 'requests', None, None)])   # shell redirect
        self.assertEqual(names('bash -c "npm i left-pad"'), [('npm', 'left-pad', None, None)])
        self.assertEqual(names('npm i react\npip install flask'), [('npm', 'react', None, None), ('pypi', 'flask', None, None)])
        self.assertEqual(names('npm i react \\\n  lodash'), [('npm', 'react', None, None), ('npm', 'lodash', None, None)])

    def test_segments_and_prefix(self):
        ts = sg.parse_command('yarn add a-pkg && python3 -m pip install b-pkg')
        self.assertEqual([t.segment for t in ts], ['yarn add a-pkg', 'python3 -m pip install b-pkg'])
        self.assertEqual([t.prefix for t in ts], [['yarn', 'add'], ['python3', '-m', 'pip', 'install']])


class TestSimilarity(unittest.TestCase):
    def test_lev_within_matches_full_dp(self):
        def lev(a, b):
            prev = list(range(len(b) + 1))
            for i, ca in enumerate(a, 1):
                cur = [i]
                for j, cb in enumerate(b, 1):
                    cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
                prev = cur
            return prev[-1]
        rng = random.Random(0)
        for _ in range(3000):
            a = ''.join(rng.choice('abc-') for _ in range(rng.randint(0, 8)))
            b = ''.join(rng.choice('abc-') for _ in range(rng.randint(0, 8)))
            for k in (1, 2, 3):
                self.assertEqual(sg.lev_within(a, b, k), min(lev(a, b), k + 1), (a, b, k))

    def test_affix_and_edit(self):
        cfg = sg.Config()
        self.assertEqual(POP.similar('npm', 'howler.js', cfg)['name'], 'howler')
        self.assertEqual(POP.similar('npm', 'howler.js', cfg)['detail'], '.js')
        self.assertEqual(POP.similar('npm', 'react-js', cfg)['name'], 'react')
        self.assertEqual(POP.similar('pypi', 'sklearn', cfg)['name'], 'scikit-learn')       # import alias
        self.assertEqual(POP.similar('pypi', 'dotenv', cfg)['name'], 'python-dotenv')
        self.assertEqual(POP.similar('pypi', 'py-requests', cfg)['kind'], 'affix')
        s = POP.similar('npm', 'expresss', cfg)
        self.assertEqual((s['name'], s['kind'], s['detail']), ('express', 'edit', 1))
        self.assertIsNone(POP.similar('npm', 'expresss', sg.Config(max_edit=0)))
        self.assertIsNone(POP.similar('npm', 'expresss', sg.Config(sim_min_len=10)))
        self.assertIsNone(POP.similar('npm', 'expresss', sg.Config(sim_top=3)))   # express is rank 5
        self.assertIsNone(POP.similar('npm', 'howler.js', sg.Config(affixes=False, max_edit=1)))
        self.assertIsNone(POP.similar('npm', 'completely-different', cfg))
        self.assertIsNone(POP.similar('npm', 'react', cfg))                      # itself is not a near-miss


class TestOSV(unittest.TestCase):
    def test_mal_record_and_hits(self):
        all_v = sg.mal_record({'id': 'MAL-1', 'affected': [{'package': {'name': 'x'}, 'ranges': [{'type': 'SEMVER', 'events': [{'introduced': '0'}]}]}]}, 'npm', 'x')
        one_v = sg.mal_record({'id': 'MAL-2', 'affected': [{'package': {'name': 'x'}, 'versions': ['5.6.1']}]}, 'npm', 'x')
        rng = sg.mal_record({'id': 'MAL-3', 'affected': [{'package': {'name': 'x'}, 'ranges': [{'type': 'SEMVER', 'events': [{'introduced': '1.0.0'}, {'fixed': '1.2.0'}]}]}]}, 'npm', 'x')
        self.assertTrue(all_v['all'])
        self.assertEqual(sg.mal_hits([all_v, one_v, rng], '5.6.2'), (['MAL-1'], ['MAL-2', 'MAL-3']))
        self.assertEqual(sg.mal_hits([one_v], '5.6.1'), (['MAL-2'], []))
        self.assertEqual(sg.mal_hits([rng], '1.1.9'), (['MAL-3'], []))
        self.assertEqual(sg.mal_hits([rng], '1.2.0'), ([], ['MAL-3']))
        self.assertEqual(sg.mal_hits([one_v], None), (['MAL-2'], []))   # package gone: any record blocks


class TestParsers(unittest.TestCase):
    def test_npm_packument(self):
        d = {'dist-tags': {'latest': '2.1.2'}, 'time': {'created': '2025-04-15T16:20:26.723Z', '2.1.2': '2025-04-15T16:20:27Z'},
             'versions': {'2.1.2': {'dist': {'fileCount': 1}}}, 'readme': 'ERROR: No README data found!'}
        f = sg.parse_npm_packument(d)
        self.assertEqual((f['exists'], f['n_versions'], f['readme_len'], f['file_count'], f['placeholder']), (True, 1, 0, 1, False))
        self.assertTrue(sg.parse_npm_packument({'dist-tags': {'latest': '0.0.1-security'}, 'versions': {'0.0.1-security': {}}})['placeholder'])
        self.assertEqual(sg.parse_npm_packument({'time': {'unpublished': {}}, 'versions': {}})['missing'], 'unpublished')
        ab = sg.parse_npm_packument({'dist-tags': {'latest': '1.0.0'}, 'modified': '2026-01-01', 'versions': {'1.0.0': {}, '0.9.0': {}}})
        self.assertEqual((ab['n_versions'], ab['readme_len'], ab['first']), (2, None, None))   # abbreviated: unknown, not empty

    def test_pypi_json(self):
        d = {'info': {'version': '1.0', 'description': 'x' * 300},
             'releases': {'0.9': [{'upload_time_iso_8601': '2020-01-01T00:00:00Z'}], '1.0': [{'upload_time_iso_8601': '2021-01-01T00:00:00Z'}], '0.1': []},
             'urls': [{'packagetype': 'bdist_wheel', 'size': 1000, 'filename': 'p-1.0-py3-none-any.whl',
                       'url': 'https://files.pythonhosted.org/p.whl'}, {'packagetype': 'bdist_wheel', 'size': 10,
                       'filename': 'evil.whl', 'url': 'https://evil.example/p.whl'}]}
        f = sg.parse_pypi_json(d)
        self.assertEqual((f['n_versions'], f['first'][:4], f['readme_len'], f['_wheel'][0]), (2, '2020', 300, 'https://files.pythonhosted.org/p.whl'))
        self.assertEqual(sg.parse_pypi_json({'info': {}, 'releases': {'0.1': []}})['missing'], 'no_files')

    def test_clean_strips_escapes(self):
        self.assertEqual(sg.clean('1.0\x1b[31mred‮'), '1.0[31mred')


class TestJudge(unittest.TestCase):
    def check(self, cmd, **kw):
        return guard(**kw).check_command(cmd)

    def test_demo_howler(self):
        rep = self.check('npm install howler.js')
        r = rep['results'][0]
        self.assertEqual((rep['verdict'], rep['exit_code']), ('WARN', 1))
        self.assertEqual(r['rules'], ['single_version', 'no_readme', 'tiny', 'near_popular'])
        self.assertEqual(r['suggestion']['command'], 'npm install howler')
        en = sg.render_text(rep, 'en')
        self.assertIn('[WARN] howler.js', en)
        self.assertIn('first release 2025-04, 1 version, no README, files: package.json only', en)
        self.assertIn("differs from popular package 'howler' only by '.js'", en)
        self.assertIn('→ did you mean: npm install howler', en)
        self.assertIn('[경고] howler.js', sg.render_text(rep, 'ko'))
        r2 = self.check('npm install howler.js', model_cutoff='2024-11-12')['results'][0]
        self.assertEqual(r2['rules'][0], 'recent')

    def test_demo_checksum_validator(self):
        rep = self.check('npm install checksum-validator')
        self.assertEqual((rep['verdict'], rep['exit_code']), ('BLOCK', 2))
        self.assertEqual(rep['results'][0]['rules'], ['osv_mal', 'placeholder'])
        self.assertIn('OSV malicious record MAL-2025-16887; only npm placeholder 0.0.1-security remains', sg.render_text(rep, 'en'))
        self.assertIn('[차단] checksum-validator', sg.render_text(rep, 'ko'))

    def test_not_found_and_suggestion(self):
        rep = self.check('npm i expresss')
        r = rep['results'][0]
        self.assertEqual((r['verdict'], r['rules'], r['suggestion']['command']), ('BLOCK', ['not_found'], 'npm i express'))
        self.assertIn('AI가 이름을 지어냈을 수 있습니다', sg.render_text(rep, 'ko'))
        r = self.check('pip install sklearn')['results'][0]
        self.assertEqual((r['verdict'], r['suggestion']['name']), ('BLOCK', 'scikit-learn'))
        self.assertEqual(self.check('pip install claimed-name')['results'][0]['rules'], ['no_files'])
        r = self.check('npm i expresss', max_edit=0)['results'][0]          # suggestions don't depend on the WARN threshold
        self.assertEqual(r['suggestion']['name'], 'express')

    def test_popular_with_past_malicious_version(self):
        r = self.check('npm i chalk')['results'][0]
        self.assertEqual(r['verdict'], 'PASS')
        self.assertEqual(r['notes'][0]['code'], 'past_mal')
        r = self.check('npm i chalk@5.6.1')['results'][0]
        self.assertEqual((r['verdict'], r['suggestion']['command']), ('BLOCK', 'npm i chalk'))

    def test_pass_paths(self):
        self.assertEqual(self.check('npm i react')['results'][0]['reasons'][0]['code'], 'popular_list')
        self.assertEqual(self.check('npm i left-pad')['results'][0]['reasons'][0]['code'], 'downloads')
        self.assertEqual(self.check('npm i quiet-old-lib')['results'][0]['reasons'][0]['code'], 'established')
        self.assertEqual(self.check('npm i left-pad', popular_dl=10 ** 9)['verdict'], 'PASS')   # still nothing suspicious

    def test_lite_lookup_for_popular(self):
        CALLS.clear()
        self.check('npm i react quiet-old-lib')
        self.assertEqual(sorted(CALLS), [('npm', 'quiet-old-lib', False), ('npm', 'react', True)])

    def test_recency_and_thresholds(self):
        # single-rule cases use min_rules=1 (the original proposal rule); the default needs two rules
        self.assertEqual(self.check('npm i fresh-lib', min_rules=1)['results'][0]['rules'], ['recent'])
        self.assertEqual(self.check('npm i fresh-lib')['verdict'], 'PASS')
        self.assertEqual(self.check('npm i fresh-lib', recent_days=30, min_rules=1)['verdict'], 'PASS')
        self.assertEqual(self.check('npm i fresh-lib', disabled=('recent',), min_rules=1)['verdict'], 'PASS')
        r = self.check('npm i howler.js', disabled=('near_popular', 'tiny'), min_readme=0, min_rules=1)['results'][0]
        self.assertEqual(r['rules'], ['single_version'])
        self.assertEqual(self.check('npm i howler.js')['results'][0]['verdict'], 'WARN')
        self.assertEqual(self.check('npm i quiet-old-lib', min_readme=5000, min_rules=1)['results'][0]['rules'], ['no_readme'])

    def test_mask_popular(self):
        self.assertEqual(self.check('npm i left-pad', mask_popular=True)['verdict'], 'PASS')    # downloads still count
        self.assertEqual(self.check('npm i react', mask_popular=True)['verdict'], 'PASS')       # no facts -> no rule fires

    def test_unchecked_and_errors(self):
        rep = self.check('pip install net-down git+https://github.com/a/b')
        self.assertEqual([r['verdict'] for r in rep['results']], ['UNCHECKED', 'UNCHECKED'])
        self.assertEqual(rep['exit_code'], 0)
        self.assertIn('registry lookup failed', sg.render_text(rep, 'en'))
        self.assertEqual(self.check('npm test'), {**self.check('npm test'), 'results': [], 'verdict': 'PASS', 'exit_code': 0})

    def test_offline_index_fallback(self):
        FACTS[('npm', 'osv-down-pkg')] = {'exists': True, 'latest': '1.0.0', 'first': '2016-01-01', 'n_versions': 9,
                                          'readme_len': 999, 'file_count': 9, 'weekly_dl': 5, 'mal': None}
        old = dict(sg._MAL_IDX)
        try:
            sg._MAL_IDX['npm'] = {'osv-down-pkg': None}
            r = self.check('npm i osv-down-pkg')['results'][0]
            self.assertEqual((r['verdict'], r['rules']), ('BLOCK', ['mal_index']))
            sg._MAL_IDX['npm'] = {'osv-down-pkg': ['0.9.0']}
            self.assertEqual(self.check('npm i osv-down-pkg')['verdict'], 'PASS')
        finally:
            sg._MAL_IDX.clear()
            sg._MAL_IDX.update(old)

    def test_multi_summary_and_json(self):
        rep = self.check('npm i react howler.js && npm i checksum-validator')
        self.assertEqual(rep['exit_code'], 2)
        txt = sg.render_text(rep, 'en')
        self.assertEqual(txt.count('$ '), 2)
        self.assertIn('summary: BLOCK 1 · WARN 1 · PASS 1 -> exit code 2', txt)
        js = json.loads(json.dumps(sg.to_json(rep, 'en')))
        self.assertEqual([r['verdict'] for r in js['results']], ['PASS', 'WARN', 'BLOCK'])

    def test_score_hook(self):
        g = guard()
        g.score_fn = lambda t, f: 0.91
        rep = g.check_command('npm i howler.js')
        self.assertIn('classifier score 0.91 (auxiliary)', sg.render_text(rep, 'en'))


class TestCacheAndCli(unittest.TestCase):
    def test_cache_ttl(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'c.json')
            c = sg.Cache(p, 24, 1)
            c.put('npm:a', {'exists': True, 'mal': []})
            c.put('npm:b', {'exists': False, 'mal': []})
            c.save()
            c2 = sg.Cache(p, 24, 1)
            self.assertIsNotNone(c2.get('npm:a'))
            c2.data['npm:b']['t'] -= 7200                       # negative entries expire after 1 h
            self.assertIsNone(c2.get('npm:b'))
            self.assertIsNotNone(c2.get('npm:b', stale_ok=True))

    def test_cli_offline_from_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'c.json')
            c = sg.Cache(p, 24, 1)
            c.put('npm:howler.js', dict(FACTS[('npm', 'howler.js')], detail='full'))
            c.save()
            out = io.StringIO()
            old, sys.stdout = sys.stdout, out
            try:
                code = sg.main(['--offline', '--cache', p, '--json', '--now', NOW, 'npm', 'install', 'howler.js', 'unknown-x'])
            finally:
                sys.stdout = old
            js = json.loads(out.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual([r['verdict'] for r in js['results']], ['WARN', 'UNCHECKED'])

    def test_command_string(self):
        self.assertEqual(sg.command_string(['npm i a && pip install b']), 'npm i a && pip install b')
        self.assertEqual(sg.command_string(['npm', 'i', 'a', '&&', 'pip', 'install', 'b>=1']), "npm i a && pip install 'b>=1'")


class TestHook(unittest.TestCase):
    def run_hook(self, cmd, tool='Bash', **kw):
        return hook.decide({'hook_event_name': 'PreToolUse', 'tool_name': tool, 'tool_input': {'command': cmd},
                            'cwd': '/tmp'}, guard(), **kw)

    def test_block_denies(self):
        out = self.run_hook('npm install checksum-validator')
        h = out['hookSpecificOutput']
        self.assertEqual((h['hookEventName'], h['permissionDecision']), ('PreToolUse', 'deny'))
        self.assertIn('MAL-2025-16887', h['permissionDecisionReason'])
        self.assertIn('systemMessage', out)

    def test_warn_asks_or_denies_or_informs(self):
        h = self.run_hook('npm install howler.js')['hookSpecificOutput']
        self.assertEqual(h['permissionDecision'], 'ask')
        self.assertIn('npm install howler', h['permissionDecisionReason'])
        self.assertEqual(self.run_hook('npm install howler.js', on_warn='deny')['hookSpecificOutput']['permissionDecision'], 'deny')
        h = self.run_hook('npm install howler.js', on_warn='context')['hookSpecificOutput']
        self.assertNotIn('permissionDecision', h)
        self.assertIn('howler', h['additionalContext'])

    def test_pass_and_irrelevant_are_silent(self):
        self.assertIsNone(self.run_hook('npm i react'))
        self.assertIsNone(self.run_hook('ls -la'))
        self.assertIsNone(self.run_hook('npm install howler.js', tool='Write'))
        self.assertIsNone(self.run_hook('pip install -e .'))
        self.assertIn('systemMessage', self.run_hook('pip install net-down'))    # lookup failure: fail open, but say so

    def test_main_fails_open(self):
        out = io.StringIO()
        self.assertEqual(hook.main([], stdin=io.StringIO('not json'), stdout=out), 0)
        self.assertIn('slopguard hook error', json.loads(out.getvalue())['systemMessage'])
        out = io.StringIO()
        payload = json.dumps({'tool_name': 'Bash', 'tool_input': {'command': 'npm i checksum-validator'}})
        self.assertEqual(hook.main(['--lang', 'en'], stdin=io.StringIO(payload), stdout=out, guard=guard()), 0)
        self.assertEqual(json.loads(out.getvalue())['hookSpecificOutput']['permissionDecision'], 'deny')


if __name__ == '__main__':
    unittest.main()
