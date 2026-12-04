"""Copy the main-run registry cache into the pilot field schema expected by slop/guard/eval_guard.py.
usage: python -I to_pilot_schema.py REGISTRY_JSONL OSV_INDEX_JSON OUT_LOCAL_ONLY_JSONL
Adds desc_len (= readme_len), file_count (= n_files_latest; npm dist.fileCount) and osv_ids / osv_mal (MAL-* ids from the
OSV bulk index, withdrawn ones dropped). The output lists unregistered names: keep it LOCAL_ONLY."""
import json, os, re, sys
REG, OSV, OUT = sys.argv[1:4]
assert 'LOCAL_ONLY' in os.path.basename(OUT)
pep503 = lambda n: re.sub(r'[-_.]+', '-', n).lower()
mal = json.load(open(OSV))['mal']
with open(REG) as f, open(OUT, 'w') as g:
    for l in f:
        r = json.loads(l)
        ids = [a['id'] for a in mal[r['eco']].get(r['name'] if r['eco'] == 'npm' else pep503(r['name']), []) if not a.get('withdrawn')]
        r.update(desc_len=r.get('readme_len'), file_count=r.get('n_files_latest') if r['eco'] == 'npm' else None,
                 osv_ids=ids, osv_mal=ids)
        g.write(json.dumps(r) + '\n')
