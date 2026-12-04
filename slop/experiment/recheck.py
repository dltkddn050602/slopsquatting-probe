"""Re-check whether high-risk names got registered since the snapshot (metadata only; nothing is downloaded or installed).
usage: python -I recheck.py HIGH_RISK_LOCAL_ONLY_CSV META_DIR OUT_LOCAL_ONLY_CSV [--all]
Reads the high-risk list written by analyze.py (default: rows with high_risk == True; --all re-checks every invented name),
queries PyPI / npm again with the same code as registry_check.py, and prints how many names changed status.
Output rows list unregistered names, so keep OUT_LOCAL_ONLY_CSV local (filename must contain LOCAL_ONLY)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import registry_check as rc
HR, META, OUT = sys.argv[1:4]
assert 'LOCAL_ONLY' in os.path.basename(OUT), 'output lists unregistered names: put LOCAL_ONLY in its filename'
rc.load_top(META)
hr = pd.read_csv(HR, keep_default_na=False)
if '--all' not in sys.argv:
    hr = hr[hr.high_risk.astype(str) == 'True']
items = list(zip(hr.eco, hr.name))
print('re-checking', len(items), 'names', flush=True)
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(lambda k: rc.pypi(k[1]) if k[0] == 'pypi' else rc.npm(k[1]), items))
now = pd.DataFrame(res)


def st(r):
    if r.get('exists') is None or (isinstance(r.get('exists'), float)): return 'error'
    if r['exists'] is True and r['eco'] == 'pypi' and (r.get('n_versions') or 0) == 0: return 'H_claimed_no_files'
    if r['exists'] is False: return 'H_claimed_no_files' if r['eco'] == 'pypi' and r.get('simple_http') == 200 else 'H_not_found'
    if r.get('security_placeholder') is True: return 'removed_malware_placeholder'
    return 'registered'


now['status_now'] = [st(r) for r in res]
m = hr[['eco', 'name', 'status']].rename(columns={'status': 'status_snapshot'}).merge(
    now[['eco', 'name', 'status_now', 'first', 'n_versions', 'checked_at']], on=['eco', 'name'], how='left')
m['newly_registered'] = m.status_snapshot.str.startswith('H_') & ~m.status_now.str.startswith('H_') & (m.status_now != 'error')
m.to_csv(OUT, index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(pd.crosstab(m.status_snapshot, m.status_now))
print('newly registered since snapshot:', int(m.newly_registered.sum()), 'of', int(m.status_snapshot.str.startswith('H_').sum()),
      'previously unregistered high-risk names')
