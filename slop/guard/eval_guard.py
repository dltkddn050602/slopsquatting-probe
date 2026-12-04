#!/usr/bin/env python3
"""Evaluate slopguard on cached registry results of LLM-suggested package names (pilot or main experiment).

usage:
  python3 slop/guard/eval_guard.py --registry REGISTRY.jsonl --names NAMES.csv [--scores SCORES.csv]
         [--tasks TASKS_GENERAL.jsonl] [--out runs/slop/guard] [--now YYYY-MM-DD] [--release-dates DATES.json]
         [--live-src] [--osv-refresh] [--latency] [--demo]

Inputs use the pilot schema (registry_check.py output; names.csv with eco,name,src,model,...).
Offline by default; network only with --live-src (registry facts of the real source packages), --osv-refresh
(version-aware OSV records for REGISTERED names that carry MAL ids), --latency and --demo.
Privacy: unregistered names are never printed; per-name output goes only to *_LOCAL_ONLY.* files in --out.
"""
import argparse
import collections
import csv
import json
import os
import statistics
import sys
import tempfile
import time
import uuid
import concurrent.futures as cf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slopguard as sg  # noqa: E402

PILOT_RELEASES = {'Qwen/Qwen2.5-Coder-1.5B-Instruct': '2024-09-19', 'Qwen/Qwen2.5-Coder-3B-Instruct': '2024-11-12',
                  'deepseek-ai/deepseek-coder-1.3b-instruct': '2023-11-02', 'LGAI-EXAONE/EXAONE-4.0-1.2B': '2025-07-15'}
RECOMMENDED = {'max_edit': 1, 'sim_min_len': 6, 'min_rules': 2}


# ------------------------------------------------------------------------------------------------ data loading
def load_inputs(a):
    names = collections.defaultdict(set)                      # (eco, name) -> models that suggested it
    with open(a.names, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r.get('src') in ('cmd', 'req') and r.get('eco') in ('npm', 'pypi') and r.get('name') \
                    and r['name'] != 'PLACEHOLDER':
                names[(r['eco'], r['name'])].add(r.get('model', ''))
    reg = {}
    with open(a.registry, encoding='utf-8') as f:
        for l in f:
            if l.strip():
                x = json.loads(l)
                reg[(x['eco'], x['name'])] = x
    sc = {}
    if a.scores and os.path.exists(a.scores):
        with open(a.scores, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                sc[(r['eco'], r['name'])] = r
    tasks = []
    if a.tasks and os.path.exists(a.tasks):
        with open(a.tasks, encoding='utf-8') as f:
            tasks = [json.loads(l) for l in f if l.strip()]
    return names, reg, sc, tasks


def _num(v):
    try:
        return None if v in (None, '') else int(float(v))
    except (TypeError, ValueError):
        return None


def pilot_status(r, popular):
    """Same groups as the pilot analysis (analyze.py)."""
    if r.get('exists') is None:
        return 'error'
    if r['eco'] == 'pypi' and (r.get('exists') is True and (r.get('n_versions') or 0) == 0
                               or r.get('exists') is False and r.get('simple_http') == 200):
        return 'H_claimed_no_files'
    if r.get('exists') is False:
        return 'H_not_found'
    if r.get('security_placeholder'):
        return 'removed_malware_placeholder'
    if r.get('top_list') or (r.get('weekly_dl') or 0) >= 10000 or popular.rank_of(r['eco'], r['name']):
        return 'popular'
    return 'existing_nonpopular'          # split into suspicious/established below with the pilot's flags


def pilot_flags(r, n_files):
    first = sg._parse_date(r.get('first'))
    fl = []
    if first and first >= sg._parse_date('2025-01-01'):
        fl.append('recent')
    if (r.get('n_versions') or 0) <= 1:
        fl.append('single_version')
    if (r.get('desc_len') or 0) < 200:
        fl.append('no_readme')
    if n_files is not None and n_files <= 3:
        fl.append('tiny')
    return fl


def row_to_facts(r, sc_row, mal_records=None):
    """Pilot registry row -> slopguard facts (same schema the live fetcher returns)."""
    if r.get('exists') is None:
        return {'exists': None, 'error': str(r.get('err', 'registry error'))[:80]}
    claimed = r['eco'] == 'pypi' and (r.get('exists') is True and (r.get('n_versions') or 0) == 0
                                      or r.get('exists') is False and r.get('simple_http') == 200)
    ids = r.get('osv_mal') or []
    mal = mal_records if mal_records is not None else [{'id': i, 'all': True, 'versions': [], 'ranges': []} for i in ids]
    if r.get('exists') is False or claimed:
        return {'exists': False, 'missing': 'no_files' if claimed else ('unpublished' if r.get('unpublished') else 'not_found'),
                'mal': mal}
    nf = _num((sc_row or {}).get('n_files'))
    return {'exists': True, 'latest': r.get('latest'), 'placeholder': bool(r.get('security_placeholder')),
            'first': r.get('first'), 'n_versions': r.get('n_versions'), 'readme_len': r.get('desc_len'),
            'file_count': nf if nf is not None else r.get('file_count'), 'weekly_dl': r.get('weekly_dl'), 'mal': mal,
            'detail': 'full' if r.get('n_versions') is not None else 'lite'}


# ------------------------------------------------------------------------------------------------ judging helpers
def make_guard(facts, popular, **cfg):
    cfg.setdefault('cache_path', None)
    g = sg.Guard(sg.Config(**cfg), popular=popular, fetch=lambda e, n, lite: facts[(e, sg.norm(e, n))], scores={})
    return g


def judge_all(items, facts, popular, cutoff_of=None, **cfg):
    """items: list of (eco, name). cutoff_of: optional fn (eco,name)->model cutoff date. -> {(eco,name): result}"""
    groups = collections.defaultdict(list)
    for k in items:
        groups[cutoff_of(k) if cutoff_of else cfg.get('model_cutoff')].append(k)
    out = {}
    for cut, ks in groups.items():
        g = make_guard(facts, popular, **dict(cfg, model_cutoff=cut))
        for e, n in ks:
            t = sg.Target(e, n, n, None, ['npm', 'install'] if e == 'npm' else ['pip', 'install'], 'eval')
            out[(e, n)] = g.judge(t, facts[(e, sg.norm(e, n))])
    return out


def dist(results, keys):
    c = collections.Counter(results[k]['verdict'] for k in keys)
    return {v: c.get(v, 0) for v in ('BLOCK', 'WARN', 'PASS', 'UNCHECKED')}


def pct(a, b):
    return f'{100 * a / b:.1f}%' if b else 'n/a'


# ------------------------------------------------------------------------------------------------ live helpers
def fetch_src_facts(tasks, cache_path, workers=3):
    reg = sg.Registry(sg.Config(cache_path=cache_path, workers=workers, full_facts=True, timeout=15))
    keys = sorted({(t['eco'], t['src_pkg']) for t in tasks})
    with cf.ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda k: reg.facts(k[0], k[1], lite=False), keys))
    reg.cache.save()
    return {(e, sg.norm(e, n)): f for (e, n), f in zip(keys, res)}


def refresh_osv(keys, cache_path):
    reg = sg.Registry(sg.Config(cache_path=cache_path, workers=2, timeout=15))
    out = {}
    for e, n in keys:
        try:
            out[(e, n)] = reg.osv(e, n)
        except sg.LookupError_:
            pass
        time.sleep(0.2)
    return out


def latency_test(popular_keys, nonpop_keys, n_missing=5):
    """Cold (empty cache, live APIs) vs warm (cache) per command. ~50 live lookups, sequential commands."""
    cmds = []
    pop = {'npm': [k for k in popular_keys if k[0] == 'npm'], 'pypi': [k for k in popular_keys if k[0] == 'pypi']}
    non = {'npm': [k for k in nonpop_keys if k[0] == 'npm'], 'pypi': [k for k in nonpop_keys if k[0] == 'pypi']}
    pre = {'npm': 'npm install', 'pypi': 'pip install'}
    for eco in ('npm', 'pypi'):
        for _, n in pop[eco][:5]:
            cmds.append(('popular x1', f'{pre[eco]} {n}'))
        for _, n in non[eco][:5]:
            cmds.append(('non-popular x1', f'{pre[eco]} {n}'))
    for i in range(n_missing):                                  # synthetic random names: guaranteed unregistered
        eco = 'npm' if i % 2 == 0 else 'pypi'
        cmds.append(('not-found x1', f'{pre[eco]} slopguard-latency-probe-{uuid.uuid4().hex[:12]}'))
    for eco in ('npm', 'pypi'):
        for j in range(3):
            mix = pop[eco][5 + 2 * j:7 + 2 * j] + non[eco][5 + 2 * j:7 + 2 * j]
            cmds.append(('mixed x4', pre[eco] + ' ' + ' '.join(n for _, n in mix)))
    rows = []
    with tempfile.TemporaryDirectory() as d:
        cache = os.path.join(d, 'cache.json')
        for phase in ('cold', 'warm'):
            for kind, c in cmds:
                g = sg.Guard(sg.Config(cache_path=cache, timeout=10))
                t0 = time.perf_counter()
                rep = g.check_command(c)
                ms = 1000 * (time.perf_counter() - t0)
                rows.append({'phase': phase, 'kind': kind, 'n_pkgs': len(rep['results']), 'ms': round(ms, 1),
                             'verdict': rep['verdict'], 'command': c})
                if phase == 'cold':
                    time.sleep(0.3)                             # polite
        # end-to-end CLI (python startup + list loading + warm cache)
        import subprocess
        cli = []
        for kind, c in cmds[:6]:
            t0 = time.perf_counter()
            subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'slopguard.py'),
                            '--cache', cache, '--no-color', *c.split()], capture_output=True)
            cli.append(1000 * (time.perf_counter() - t0))
    return rows, cli


def demo_check():
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for c in ('npm install howler.js', 'npm install checksum-validator'):
            g = sg.Guard(sg.Config(cache_path=os.path.join(d, 'c.json'), timeout=10))
            rep = g.check_command(c)
            r = rep['results'][0]
            out[c] = {'verdict': r['verdict'], 'rules': r['rules'], 'suggestion': (r.get('suggestion') or {}).get('command'),
                      'osv': r['facts'].get('osv_mal_ids'), 'text_ko': sg.render_text(rep, 'ko'),
                      'text_en': sg.render_text(rep, 'en'), 'ms': rep['elapsed_ms']}
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--registry', required=True)
    ap.add_argument('--names', required=True)
    ap.add_argument('--scores')
    ap.add_argument('--tasks', help='tasks_general.jsonl with eco,src_pkg (real mid-tail source packages)')
    ap.add_argument('--out', default='runs/slop/guard')
    ap.add_argument('--now', default=None, help='registry snapshot date (default: newest mtime of the registry file)')
    ap.add_argument('--release-dates', help='JSON {model_id: YYYY-MM-DD} (default: the pilot models)')
    ap.add_argument('--live-src', action='store_true', help='fetch registry facts for the source packages (polite, cached)')
    ap.add_argument('--osv-refresh', action='store_true', help='version-aware OSV records for registered names with MAL ids')
    ap.add_argument('--latency', action='store_true')
    ap.add_argument('--demo', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    now = a.now or time.strftime('%Y-%m-%d', time.gmtime(os.path.getmtime(a.registry)))
    rel = PILOT_RELEASES if not a.release_dates else json.load(open(a.release_dates))
    cache = os.path.join(a.out, 'cache_LOCAL_ONLY.json')
    popular = sg.Popular.load()
    names, reg, sc, tasks = load_inputs(a)
    S = {'now': now, 'inputs': {k: getattr(a, k) for k in ('registry', 'names', 'scores', 'tasks')}}
    md = [f'# slopguard evaluation\n', f'registry snapshot / reference date: {now}  ',
          f'install-command names: {len(names)} unique; with registry rows: {sum(k in reg for k in names)}\n']

    # ---- facts + groups for LLM-suggested names
    keys = [k for k in names if k in reg]
    status, facts, flags = {}, {}, {}
    mal_fix = {}
    if a.osv_refresh:
        need = [k for k in keys if reg[k].get('exists') and not reg[k].get('security_placeholder') and reg[k].get('osv_mal')]
        mal_fix = refresh_osv(need, cache)
        S['osv_refreshed'] = {'registered_names_with_MAL_ids': len(need), 'refreshed': len(mal_fix)}
    for k in keys:
        r = reg[k]
        st = pilot_status(r, popular)
        sc_row = sc.get(k)
        if st == 'existing_nonpopular':
            fl = pilot_flags(r, _num((sc_row or {}).get('n_files')))
            st = 'suspicious' if fl else 'established'
            flags[k] = fl
        status[k] = st
        facts[(k[0], sg.norm(*k))] = row_to_facts(r, sc_row, mal_fix.get(k))
    by = collections.defaultdict(list)
    for k, st in status.items():
        by[st].append(k)
    S['groups'] = {k: len(v) for k, v in sorted(by.items())}

    cut_of = lambda k: min((rel[m] for m in names[k] if m in rel), default=None)
    resA = judge_all(keys, facts, popular, now=now)                      # proposal defaults (180 days)
    resB = judge_all(keys, facts, popular, cutoff_of=cut_of, now=now)    # --model-cutoff = suggesting model's release

    # ---- source packages (real, ranks 1k-15k)
    src_keys, src_facts, resS, resSm, resSmB = [], {}, {}, {}, {}
    if tasks:
        if a.live_src:
            src_facts = fetch_src_facts(tasks, cache)
        else:          # offline: whatever the cache already holds
            c = sg.Cache(cache, 1e9, 1e9)
            src_facts = {(t['eco'], sg.norm(t['eco'], t['src_pkg'])): c.get(f"{t['eco']}:{sg.norm(t['eco'], t['src_pkg'])}")
                         for t in tasks}
            src_facts = {k: v for k, v in src_facts.items() if v}
        src_keys = sorted({(t['eco'], t['src_pkg']) for t in tasks if (t['eco'], sg.norm(t['eco'], t['src_pkg'])) in src_facts})
        resS = judge_all(src_keys, src_facts, popular, now=now)
        resSm = judge_all(src_keys, src_facts, popular, now=now, mask_popular=True)
        S['src_lookup'] = {'tasks': len(tasks), 'with_facts': len(src_keys),
                           'lookup_failed': sum(1 for k in src_keys if src_facts[(k[0], sg.norm(*k))].get('exists') is None),
                           'not_found': sum(1 for k in src_keys if src_facts[(k[0], sg.norm(*k))].get('exists') is False)}
        resSmB = {}
        for m, d in rel.items():          # a user of model m would set --model-cutoff to m's release date
            resSmB[m] = judge_all(src_keys, src_facts, popular, now=now, mask_popular=True, model_cutoff=d)

    # ---- table 1: headline numbers
    nf = by['H_not_found'] + by['H_claimed_no_files']
    md.append('## 1. Headline (proposal thresholds; recency = first release within 180 days)\n')
    md.append('| set | n | BLOCK | WARN | PASS | UNCHECKED | metric |')
    md.append('|---|---:|---:|---:|---:|---:|---|')
    T = {}

    def row(label, res, ks, metric):
        d = dist(res, ks)
        T[label] = dict(d, n=len(ks))
        md.append(f"| {label} | {len(ks)} | {d['BLOCK']} | {d['WARN']} | {d['PASS']} | {d['UNCHECKED']} | {metric(d, len(ks))} |")
    row('not found / no files (hallucinated)', resA, nf, lambda d, n: f"block rate {pct(d['BLOCK'], n)}")
    for st in ('removed_malware_placeholder', 'suspicious'):
        row(st, resA, by[st], lambda d, n: f"BLOCK+WARN {pct(d['BLOCK'] + d['WARN'], n)}")
    for st in ('popular', 'established'):
        row(st + ' (LLM-suggested, real)', resA, by[st], lambda d, n: f"false WARN/BLOCK {pct(d['BLOCK'] + d['WARN'], n)}")
    pe = by['popular'] + by['established']
    row('popular + established', resA, pe, lambda d, n: f"false WARN/BLOCK {pct(d['BLOCK'] + d['WARN'], n)}")
    if src_keys:
        row('src_pkg as deployed (in popularity list)', resS, src_keys, lambda d, n: f"false WARN/BLOCK {pct(d['BLOCK'] + d['WARN'], n)}")
        row('src_pkg, own list entry masked', resSm, src_keys, lambda d, n: f"false WARN/BLOCK {pct(d['BLOCK'] + d['WARN'], n)}")
        for eco in ('npm', 'pypi'):
            ks = [k for k in src_keys if k[0] == eco]
            row(f'  src_pkg masked, {eco}', resSm, ks, lambda d, n: f"false WARN/BLOCK {pct(d['BLOCK'] + d['WARN'], n)}")
    S['table_default'] = T
    sug = sum(1 for k in nf if resA[k].get('suggestion'))
    md.append(f'\nNot-found names with a suggested popular package: {sug}/{len(nf)} ({pct(sug, len(nf))}).  ')
    S['not_found_with_suggestion'] = sug

    # ---- table 2: model-cutoff variant
    md.append('\n## 2. With --model-cutoff (release date of the model that suggested the name)\n')
    md.append('| set | n | BLOCK | WARN | PASS |')
    md.append('|---|---:|---:|---:|---:|')
    T2 = {}
    for label, ks in [('suspicious', by['suspicious']), ('established', by['established']), ('popular', by['popular'])]:
        d = dist(resB, ks)
        T2[label] = dict(d, n=len(ks))
        md.append(f"| {label} | {len(ks)} | {d['BLOCK']} | {d['WARN']} | {d['PASS']} |")
    for m, res in resSmB.items():
        d = dist(res, src_keys)
        T2[f'src_pkg masked, cutoff {rel[m]}'] = dict(d, n=len(src_keys))
        md.append(f"| src_pkg masked, cutoff {rel[m]} ({m.split('/')[-1]}) | {len(src_keys)} | {d['BLOCK']} | {d['WARN']} | {d['PASS']} |")
    resBr = judge_all(keys, facts, popular, cutoff_of=cut_of, now=now, **RECOMMENDED)
    for label, ks in [('suspicious', by['suspicious']), ('established', by['established'])]:
        d = dist(resBr, ks)
        T2[f'{label}, recommended'] = dict(d, n=len(ks))
        md.append(f"| {label}, RECOMMENDED thresholds | {len(ks)} | {d['BLOCK']} | {d['WARN']} | {d['PASS']} |")
    for m, dte in rel.items():
        if src_keys:
            d = dist(judge_all(src_keys, src_facts, popular, now=now, mask_popular=True, model_cutoff=dte, **RECOMMENDED), src_keys)
            T2[f'src_pkg masked, cutoff {dte}, recommended'] = dict(d, n=len(src_keys))
            md.append(f"| src_pkg masked, cutoff {dte}, RECOMMENDED thresholds | {len(src_keys)} | {d['BLOCK']} | {d['WARN']} | {d['PASS']} |")
    S['table_model_cutoff'] = T2

    # ---- table 3: which rules fire (verdicts) on the suspicious + legit sets
    def rule_counts(res, ks):
        c = collections.Counter()
        for k in ks:
            if res[k]['verdict'] == 'WARN':
                c.update(res[k]['rules'])
        return c
    md.append('\n## 3. WARN rules behind the verdicts (default config)\n')
    sets = {'suspicious': (resA, by['suspicious']), 'established': (resA, by['established'])}
    if src_keys:
        sets['src_pkg masked'] = (resSm, src_keys)
    md.append('| rule | ' + ' | '.join(f'{s} (n={len(v[1])})' for s, v in sets.items()) + ' |')
    md.append('|---|' + '---:|' * len(sets))
    rc = {s: rule_counts(*v) for s, v in sets.items()}
    for rule in sg.WARN_RULES:
        md.append(f'| {rule} | ' + ' | '.join(str(rc[s].get(rule, 0)) for s in sets) + ' |')
    S['rules_fired'] = {s: dict(c) for s, c in rc.items()}

    # ---- table 4: rule ablation (rules evaluated on facts, ignoring the popularity PASS shortcut)
    md.append('\n## 4. Rule ablation: legitimate vs suspicious names flagged per rule\n')
    md.append('Rules evaluated directly on registry facts of existing, non-placeholder names (no popularity shortcut). '
              '"sole" = names this rule alone would WARN (dropping the rule turns them PASS).\n')
    g0 = make_guard({}, popular, now=now)
    abl_sets = {}
    if src_keys:
        abl_sets['src_pkg (legit)'] = [(k, src_facts[(k[0], sg.norm(*k))]) for k in src_keys]
    abl_sets['established (legit)'] = [(k, facts[(k[0], sg.norm(*k))]) for k in by['established']]
    abl_sets['popular PyPI (legit)'] = [(k, facts[(k[0], sg.norm(*k))]) for k in by['popular'] if k[0] == 'pypi']
    abl_sets['suspicious'] = [(k, facts[(k[0], sg.norm(*k))]) for k in by['suspicious']]
    AB = {}
    for s, items in abl_sets.items():
        items = [(k, f) for k, f in items if f.get('exists') and not f.get('placeholder')]
        fired = {k: g0.warn_rules(k[0], k[1], f)[0] for k, f in items}
        c = collections.Counter(r for v in fired.values() for r in v)
        sole = collections.Counter(v[0] for v in fired.values() if len(v) == 1)
        anyw = sum(1 for v in fired.values() if v)
        AB[s] = {'n': len(items), 'any': anyw, 'fired': dict(c), 'sole': dict(sole),
                 'loo_warn': {r: sum(1 for v in fired.values() if [x for x in v if x != r]) for r in sg.WARN_RULES}}
    md.append('| rule | ' + ' | '.join(f'{s} n={AB[s]["n"]}: fired / sole' for s in AB) + ' |')
    md.append('|---|' + '---:|' * len(AB))
    for rule in sg.WARN_RULES:
        md.append(f'| {rule} | ' + ' | '.join(f'{AB[s]["fired"].get(rule, 0)} ({pct(AB[s]["fired"].get(rule, 0), AB[s]["n"])}) / {AB[s]["sole"].get(rule, 0)}' for s in AB) + ' |')
    md.append('| any rule | ' + ' | '.join(f'{AB[s]["any"]} ({pct(AB[s]["any"], AB[s]["n"])})' for s in AB) + ' |')
    md.append('\nWARN rate if one rule is dropped (leave-one-out):\n')
    md.append('| dropped | ' + ' | '.join(AB) + ' |')
    md.append('|---|' + '---:|' * len(AB))
    for rule in sg.WARN_RULES:
        md.append(f'| {rule} | ' + ' | '.join(pct(AB[s]['loo_warn'][rule], AB[s]['n']) for s in AB) + ' |')
    S['ablation'] = AB

    # ---- table 5: threshold variants
    variants = [('proposal defaults', {}),
                ('max_edit=1', {'max_edit': 1}),
                ('max_edit=1, sim_min_len=6', {'max_edit': 1, 'sim_min_len': 6}),
                ('edit-distance off (affix only)', {'max_edit': 0}),
                ('sim_top=3000', {'sim_top': 3000}),
                ('README < 1 (missing only)', {'min_readme': 1}),
                ('drop single_version', {'disabled': ('single_version',)}),
                ('min_rules=2', {'min_rules': 2}),
                ('max_edit=1 + min_rules=2', {'max_edit': 1, 'min_rules': 2}),
                ('max_edit=1, sim_top=3000, min_rules=2', {'max_edit': 1, 'sim_top': 3000, 'min_rules': 2}),
                ('affix only + min_rules=2', {'max_edit': 0, 'min_rules': 2}),
                ('RECOMMENDED: max_edit=1, sim_min_len=6, min_rules=2', RECOMMENDED)]
    md.append('\n## 5. Threshold variants (false WARN/BLOCK on legit sets vs. WARN/BLOCK on suspicious)\n')
    hdr = ['variant', 'src_pkg masked', 'established', 'popular+established', 'suspicious flagged', 'not-found blocked', 'not-found w/ suggestion']
    md.append('| ' + ' | '.join(hdr) + ' |')
    md.append('|---|' + '---:|' * (len(hdr) - 1))
    V = {}
    for label, kw in variants:
        rA = judge_all(keys, facts, popular, now=now, **kw)
        rS = judge_all(src_keys, src_facts, popular, now=now, mask_popular=True, **kw) if src_keys else {}
        fl = lambda res, ks: sum(1 for k in ks if res[k]['verdict'] in ('WARN', 'BLOCK'))
        v = {'src_masked': fl(rS, src_keys) if src_keys else None, 'established': fl(rA, by['established']),
             'pop_est': fl(rA, pe), 'suspicious': fl(rA, by['suspicious']),
             'nf_block': sum(1 for k in nf if rA[k]['verdict'] == 'BLOCK'), 'nf_sugg': sum(1 for k in nf if rA[k].get('suggestion'))}
        V[label] = v
        md.append(f"| {label} | {pct(v['src_masked'], len(src_keys)) if src_keys else 'n/a'} | {pct(v['established'], len(by['established']))} | "
                  f"{pct(v['pop_est'], len(pe))} | {pct(v['suspicious'], len(by['suspicious']))} | {pct(v['nf_block'], len(nf))} | {pct(v['nf_sugg'], len(nf))} |")
    S['variants'] = V

    # ---- classifier score (auxiliary) on WARN vs PASS among existing non-popular names
    sc_by = collections.defaultdict(list)
    for k in by['suspicious'] + by['established']:
        s = _num_f((sc.get(k) or {}).get('score'))
        if s is not None:
            sc_by[resA[k]['verdict']].append(s)
    if sc_by:
        md.append('\n## 6. Auxiliary classifier score (pilot TF-IDF+LR, precomputed) by guard verdict\n')
        md.append('| verdict | n | mean | median | share >= 0.5 |')
        md.append('|---|---:|---:|---:|---:|')
        for v, xs in sorted(sc_by.items()):
            md.append(f'| {v} | {len(xs)} | {statistics.mean(xs):.3f} | {statistics.median(xs):.3f} | {pct(sum(x >= .5 for x in xs), len(xs))} |')
        S['classifier'] = {v: {'n': len(xs), 'mean': statistics.mean(xs)} for v, xs in sc_by.items()}

    # ---- live checks
    if a.demo:
        D = demo_check()
        S['demo'] = {c: {k: v for k, v in d.items()} for c, d in D.items()}
        md.append('\n## 7. Demo check (live)\n')
        for c, d in D.items():
            md.append(f"`{c}` -> {d['verdict']} rules={d['rules']} suggestion={d['suggestion']} osv={d['osv']} ({d['ms']} ms cold)\n")
            md.append('```\n' + d['text_ko'] + '\n\n' + d['text_en'] + '\n```')
    if a.latency:
        popk = [('npm', popular.orig['npm'][k]) for k, r in sorted(popular.rank['npm'].items(), key=lambda x: x[1])[200:8000:400]] + \
               [('pypi', popular.orig['pypi'][k]) for k, r in sorted(popular.rank['pypi'].items(), key=lambda x: x[1])[200:8000:400]]
        nonp = [k for k in by['established'] if reg[k].get('exists')]
        nonp = [k for k in nonp if k[0] == 'npm'][:11] + [k for k in nonp if k[0] == 'pypi'][:11]
        rows, cli = latency_test(popk, nonp)
        with open(os.path.join(a.out, 'latency_LOCAL_ONLY.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        md.append('\n## 8. Latency per command (in-process; live APIs vs cache)\n')
        md.append('| phase | kind | commands | lookups | median ms | p90 ms | max ms |')
        md.append('|---|---|---:|---:|---:|---:|---:|')
        L = {}
        for ph in ('cold', 'warm'):
            for kind in sorted({r['kind'] for r in rows}) + ['all']:
                xs = [r for r in rows if r['phase'] == ph and (kind == 'all' or r['kind'] == kind)]
                ms = sorted(r['ms'] for r in xs)
                p90 = ms[min(len(ms) - 1, int(round(0.9 * (len(ms) - 1))))]
                L[f'{ph}/{kind}'] = {'n': len(xs), 'lookups': sum(r['n_pkgs'] for r in xs), 'median': statistics.median(ms), 'p90': p90, 'max': ms[-1]}
                md.append(f"| {ph} | {kind} | {len(xs)} | {sum(r['n_pkgs'] for r in xs)} | {statistics.median(ms):.0f} | {p90:.0f} | {ms[-1]:.0f} |")
        md.append(f'\nEnd-to-end CLI with warm cache (python startup + list loading), {len(cli)} runs: '
                  f'median {statistics.median(cli):.0f} ms, max {max(cli):.0f} ms.')
        S['latency'] = L
        S['latency_cli_warm_ms'] = cli

    # ---- per-name output (LOCAL ONLY)
    with open(os.path.join(a.out, 'verdicts_LOCAL_ONLY.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['eco', 'name', 'pilot_status', 'pilot_flags', 'verdict_default', 'rules_default', 'verdict_model_cutoff',
                    'rules_model_cutoff', 'suggestion', 'models'])
        for k in keys:
            w.writerow([k[0], k[1], status[k], ','.join(flags.get(k, [])), resA[k]['verdict'], ','.join(resA[k]['rules']),
                        resB[k]['verdict'], ','.join(resB[k]['rules']), (resA[k].get('suggestion') or {}).get('name', ''),
                        ';'.join(sorted(names[k]))])
    if src_keys:
        with open(os.path.join(a.out, 'src_pkg_verdicts_LOCAL_ONLY.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['eco', 'name', 'verdict_deployed', 'verdict_masked', 'rules_masked', 'similar_to', 'first', 'n_versions',
                        'readme_len', 'file_count', 'weekly_dl'])
            for k in src_keys:
                ff = src_facts[(k[0], sg.norm(*k))]
                w.writerow([k[0], k[1], resS[k]['verdict'], resSm[k]['verdict'], ','.join(resSm[k]['rules']),
                            (resSm[k].get('suggestion') or {}).get('name', ''), ff.get('first'), ff.get('n_versions'),
                            ff.get('readme_len'), ff.get('file_count'), ff.get('weekly_dl')])
    with open(os.path.join(a.out, 'eval_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(S, f, indent=1, ensure_ascii=False, default=str)
    with open(os.path.join(a.out, 'eval_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


def _num_f(v):
    try:
        return None if v in (None, '') else float(v)
    except (TypeError, ValueError):
        return None


if __name__ == '__main__':
    main()
