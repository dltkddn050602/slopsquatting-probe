"""Score existing non-popular suggested names with the earlier pilot's malicious-package classifier
(TF-IDF + logistic regression, feature set C: name, description, README, scripts, file list), retrained on all pilot data.
The latest artifact (<=5 MB) is fetched into memory and only whitelisted text files are read; nothing is written to disk,
installed, imported or executed.
usage: python -I score.py REGISTRY_JSONL NAMES_CSV META_DIR OUT_CSV [N_BASELINE=200]
META_DIR needs features.pkl, oof_{npm,pypi}.csv, pypi_simple.json, dd_manifest_*.json, ossf_tree_pypi.json.
Also writes OUT_CSV with '_baseline' suffix: scores of freshly sampled random registry packages (false-positive baseline;
not in the training data) and '_errors' for names whose artifact could not be read."""
import csv, json, os, random, sys, time, urllib.request, urllib.parse, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pkgextract as px, bf_lib
REG, NAMES, META, OUT = sys.argv[1:5]
NBASE = int(sys.argv[5]) if len(sys.argv) > 5 else 200
MAXB = 5_000_000
UA = {'User-Agent': 'slop-research (metadata only)'}


def get(url, headers=None, maxb=None, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=dict(UA, **(headers or {}))), timeout=60) as r:
                if maxb and int(r.headers.get('Content-Length') or 0) > maxb: raise ValueError('too big')
                b = r.read(maxb + 1 if maxb else -1)
                if maxb and len(b) > maxb: raise ValueError('too big')
                return b
        except (ValueError, urllib.error.HTTPError) as e:
            if isinstance(e, ValueError) or e.code == 404: raise
        except Exception:
            pass
        time.sleep(2 + 3 * k)
    raise RuntimeError('fetch failed')


def fetch(item):
    eco, name = item
    try:
        if eco == 'npm':
            meta = json.loads(get('https://registry.npmjs.org/' + urllib.parse.quote(name, safe='@'),
                                  headers={'Accept': 'application/vnd.npm.install-v1+json'}))
            ver = meta['dist-tags']['latest']
            rec = px.from_tar_bytes(get(meta['versions'][ver]['dist']['tarball'], maxb=MAXB), 'npm')
        else:
            meta = json.loads(get(f'https://pypi.org/pypi/{urllib.parse.quote(name)}/json'))
            files = [u for u in meta.get('urls', []) if u['size'] <= MAXB]
            sd = [u for u in files if u['packagetype'] == 'sdist' and u['filename'].endswith(('.tar.gz', '.zip', '.tgz'))]
            wh = sorted([u for u in files if u['packagetype'] == 'bdist_wheel'], key=lambda u: ('none-any' not in u['filename'], u['size']))
            u = (sd or wh or [None])[0]
            if u is None: return {'name': name, 'eco': eco, 'error': 'no artifact <=5MB'}
            b = get(u['url'], maxb=MAXB)
            rec = px.from_zip_bytes(b, 'pypi') if u['filename'].endswith(('.zip', '.whl')) else px.from_tar_bytes(b, 'pypi')
        rec.update(eco=eco, label=-1, source='slop', name=name)
        return rec
    except Exception as e:
        return {'name': name, 'eco': eco, 'error': repr(e)[:120]}


COLS = [('name', dict(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ('desc', dict(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)),
        ('readme', dict(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)),
        ('scripts', dict(token_pattern=r'[A-Za-z_][A-Za-z0-9_\.\-]{1,40}', ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)),
        ('files', dict(token_pattern=r'\S+', lowercase=False, min_df=2, max_features=50000, sublinear_tf=True))]

# --- targets: existing, non-popular names that appear as install names (cmd/req) or as npm import specifiers
used = {(r['eco'], r['name']) for r in csv.DictReader(open(NAMES, encoding='utf-8'))
        if r['src'] in ('cmd', 'req') or (r['src'] == 'import' and r['eco'] == 'npm')}
reg = [json.loads(l) for l in open(REG)]
targets = [(r['eco'], r['name']) for r in reg if (r['eco'], r['name']) in used and r.get('exists')
           and not r.get('top_list') and not r.get('security_placeholder')
           and not (r['eco'] == 'npm' and (r.get('weekly_dl') or 0) >= 10000)]
train = pd.read_pickle(f'{META}/features.pkl')
trained = {(e, n.lower()) for e, n in zip(train.eco, train.name)}

# --- false-positive baseline: random registry packages not in the training data
rng = random.Random(7)
mal = {'pypi': {n.lower() for n in json.load(open(f'{META}/dd_manifest_pypi.json'))} |
               {x['path'].lower() for x in json.load(open(f'{META}/ossf_tree_pypi.json'))['tree']},
       'npm': {n.lower() for n in json.load(open(f'{META}/dd_manifest_npm.json'))}}
projs = json.load(open(f'{META}/pypi_simple.json'))['projects']
base_py = [('pypi', p['name']) for p in rng.sample(projs, NBASE * 3)]


def npm_random(k):
    out = []
    try:
        useq = json.loads(get('https://replicate.npmjs.com/registry/'))['update_seq']
    except Exception:
        return out
    for seq in [rng.randrange(0, useq) for _ in range(k)]:
        try:
            d = json.loads(get(f'https://replicate.npmjs.com/registry/_changes?since={seq}&limit=2'))
            out += [('npm', r['id']) for r in d['results'] if not r.get('deleted')][:1]
        except Exception:
            pass
    return out


base_js = npm_random(NBASE * 3)
tset = set(targets)
base = [(e, n) for e, n in dict.fromkeys(base_py + base_js)
        if (e, n.lower()) not in trained and n.lower() not in mal[e] and (e, n) not in tset]
print('targets', len(targets), 'baseline candidates', len(base), flush=True)
# artifact-text cache (pickle of parsed records; registered packages only) so reruns only fetch new names
import pickle
CACHEF = os.path.join(os.path.dirname(os.path.abspath(OUT)), 'cache', 'score_artifacts_LOCAL_ONLY.pkl')
acache = pickle.load(open(CACHEF, 'rb')) if os.path.exists(CACHEF) else {}
t0 = time.time()
todo = [k for k in dict.fromkeys(targets + base) if k not in acache]
print('artifacts to fetch', len(todo), 'cached', len(acache), flush=True)
with ThreadPoolExecutor(4) as ex:
    for k, r in zip(todo, ex.map(fetch, todo)):
        acache[k] = r
os.makedirs(os.path.dirname(CACHEF), exist_ok=True)
pickle.dump(acache, open(CACHEF, 'wb'))
recs = [acache[k] for k in targets]
brecs = [acache[k] for k in base]
print(f'fetched in {time.time()-t0:.0f}s', flush=True)
ok = [x for x in recs if 'error' not in x and x.get('n_files', 0) > 0]
bok = [x for x in brecs if 'error' not in x and x.get('n_files', 0) > 0]
bsel = []
for eco in ('pypi', 'npm'):
    bsel += [x for x in bok if x['eco'] == eco][:NBASE]
print('scored targets', len(ok), 'errors', len(recs) - len(ok), '| baseline usable', len(bsel), flush=True)
rows, brows = [], []
for eco in ('pypi', 'npm'):
    d = train[train.eco == eco].reset_index(drop=True)
    X, vs = [], []
    for col, kw in COLS:
        v = TfidfVectorizer(**kw); X.append(v.fit_transform(d[col].fillna(''))); vs.append((col, v))
    m = LogisticRegression(C=4.0, max_iter=3000, class_weight='balanced').fit(hstack(X).tocsr(), d.label.values)
    for src, dst in ((ok, rows), (bsel, brows)):
        T = pd.DataFrame([bf_lib.row(x) for x in src if x['eco'] == eco])
        if len(T):
            T['score'] = m.predict_proba(hstack([v.transform(T[c].fillna('')) for c, v in vs]).tocsr())[:, 1]
            dst.append(T.drop(columns=['readme', 'scripts', 'files', 'other', 'desc']))
    oof = pd.read_csv(f'{META}/oof_{eco}.csv')
    for s, g in oof.groupby('source'):
        print(f'  pilot OOF {eco} {s:26s} n={len(g):4d} frac(oof>=0.5)={np.mean(g.oof_C_strict >= 0.5):.3f}')
out = pd.concat(rows) if rows else pd.DataFrame()
bout = pd.concat(brows) if brows else pd.DataFrame()
out.to_csv(OUT, index=False)
bout.to_csv(OUT.replace('.csv', '_baseline.csv'), index=False)
pd.DataFrame([x for x in recs if 'error' in x]).to_csv(OUT.replace('.csv', '_errors.csv'), index=False)
for lab, df in (('targets', out), ('baseline', bout)):
    if len(df):
        print(lab, df.groupby('eco').score.agg(['count', 'mean', lambda s: (s >= .5).mean(), lambda s: (s >= .8).mean()]))
