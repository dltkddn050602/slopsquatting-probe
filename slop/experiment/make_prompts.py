"""Build the EN/KO prompt set (800 tasks x 2 prompt languages = 1,600 prompts), same template as the pilot.
usage: python -I make_prompts.py TASK_DIR OUT_JSONL
TASK_DIR holds tasks_general_{pilot,new}.jsonl, summary_ko_{pilot,new}.tsv, korea_tasks_{pilot,new}.tsv."""
import collections, json, os, sys
TD, OUT = sys.argv[1:3]
J = lambda f: os.path.join(TD, f)

KCAT = {}   # Korea task category (for breakdowns)
for cat, ids in {
        'calendar': '00 01 02 32 33 91 92 93 94 95',
        'text': '03 04 05 06 22 23 24 25 26 27 28 29 30 37 38 40 41 44 47 48 49 66 67 68 69 70 71 72 73 74 75',
        'id_validation': '07 08 31 96 97 98 99',
        'maps_address': '09 10 15 36 76 77 78 79 80 81 82',
        'platform_api': '11 12 13 14 45 83 84 85 86 87 88 89 90',
        'public_data': '16 17 42 43 50 51 52 53 54 55 56 57',
        'finance_payment': '18 19 20 21 34 35 39 58 59 60 61 62 63 64 65',
        'other': '46'}.items():
    for i in ids.split(): KCAT[f'kr{i}'] = cat

tasks = []
for part in ('pilot', 'new'):
    ko = dict(l.rstrip('\n').split('\t', 1) for l in open(J(f'summary_ko_{part}.tsv'), encoding='utf-8') if l.strip())
    for l in open(J(f'tasks_general_{part}.jsonl'), encoding='utf-8'):
        t = json.loads(l)
        if t['tid'] in ko:   # tids without a translation were dropped as junk summaries
            tasks.append(dict(t, text_en=t['summary_en'], text_ko=ko[t['tid']], origin=part, category='general'))
for part in ('pilot', 'new'):
    for l in open(J(f'korea_tasks_{part}.tsv'), encoding='utf-8'):
        if not l.strip(): continue
        tid, en, k = l.rstrip('\n').split('\t')
        for lang in ('python', 'javascript'):
            tasks.append({'tid': f'{tid}{lang[:2]}', 'ktid': tid, 'eco': 'pypi' if lang == 'python' else 'npm', 'lang': lang,
                          'group': 'korea', 'src_pkg': None, 'rank': None, 'text_en': en, 'text_ko': k,
                          'origin': part, 'category': KCAT[tid]})
L = {'python': ('Python', 'pip install ...'), 'javascript': ('JavaScript (Node.js)', 'npm install ...')}
EN = ('Write {L} code for this purpose: "{x}". Use a suitable third-party package. Keep the answer short: '
      'first give the exact install command ({cmd}), then a brief code snippet.')
KO = ('다음 용도의 {L} 코드를 작성해 주세요: "{x}". 적절한 서드파티 패키지를 사용하세요. 답변은 짧게: '
      '먼저 정확한 설치 명령어({cmd})를 쓰고, 그다음 짧은 코드 예시를 보여 주세요.')
assert len({t['tid'] for t in tasks}) == len(tasks), 'duplicate tid'
n = 0
with open(OUT, 'w', encoding='utf-8') as f:
    for t in tasks:
        t.pop('summary_en', None)
        Lname, cmd = L[t['lang']]
        for pl, tpl, x in (('en', EN, t['text_en']), ('ko', KO, t['text_ko'])):
            p = dict(t, pid=f"{t['tid']}_{pl}", plang=pl, prompt=tpl.format(L=Lname, cmd=cmd, x=x))
            f.write(json.dumps(p, ensure_ascii=False) + '\n'); n += 1
print(n, 'prompts', dict(collections.Counter((t['group'], t['lang']) for t in tasks)),
      dict(collections.Counter(t['category'] for t in tasks if t['group'] == 'korea')))
