# Data

Every dataset the experiments used: prompts, model answers, extracted package names, registry lookups, and the labeled data the detectors were trained and evaluated on.
Registry states are from PyPI and npm lookups on 2026-11-30 (names that first appeared in the Qwen control were looked up on 2026-12-01).

## Datasets we built

| File | Rows | Content | Made by |
|---|---|---|---|
| `prompts.jsonl` | 1,600 | Coding prompts: 800 tasks × English/Korean. Task sources in `slop/experiment/tasks/` | `slop/experiment/make_prompts.py` |
| `answers/<model>.jsonl.gz` | 152,000 | Raw answers of the 13 models: 10 samples per prompt (1–3B) or 5 (7–8B and the control) | `slop/experiment/gen.py` |
| `names.csv.gz` | 345,641 | Package names extracted from the answers: install commands (`cmd`), requirements.txt / package.json (`req`), imports (`import`) | `slop/experiment/extract.py` |
| `registry_snapshot.jsonl.gz` | 39,768 | PyPI/npm lookup per name: exists, versions, first release, README length, files, weekly downloads, ... | `slop/experiment/registry_check.py` |
| `name_status.csv` | 32,393 | Status per name, joining the registry lookup, metadata rules and OSV malicious records | `slop/experiment/analyze.py` |
| `post_release_registered.csv` | 346 | Names first registered after the recommending model's release (10 local models) | `slop/experiment/analyze.py` |
| **`occurrences.csv.gz`** | **193,654** | **Training and evaluation data of the detectors.** One row per install name in an answer, with its label | `slop/probe/occurrences.py` |

### `answers/<model>.jsonl.gz`

| Field | Meaning |
|---|---|
| `pid` | Prompt id (`pid` in `prompts.jsonl`) |
| `model` | Hugging Face model id; revisions in `slop/probe/models.txt` |
| `sample` | Sample index for this prompt |
| `n_tokens`, `hit_max` | Generated tokens; whether the 384-token limit was reached |
| `text` | The answer |

### `status` in `name_status.csv`

| Value | Meaning | Names |
|---|---|---|
| `H_not_found` | Not on the registry → invented | 23,214 |
| `H_claimed_no_files` | On PyPI with no files → invented | 142 |
| `popular` | On a popularity list, or ≥10,000 weekly npm downloads | 4,395 |
| `established` | Registered, not popular, no suspicious traits | 2,486 |
| `suspicious` | First release in 2025 or later, a single version, README under 200 characters, 3 files or fewer, or an npm install script | 2,123 |
| `removed_malware_placeholder` | npm's `0.0.1-security` placeholder left after removing a malicious package | 32 |
| `error` | Lookup error | 1 |

### `occurrences.csv.gz` (detector training and evaluation data)

| Field | Meaning |
|---|---|
| `oid` | Row id; feature files (`extract_features.py`) and score files are keyed by it |
| `model`, `aid`, `pid`, `sample` | Model that wrote the answer, answer id (`<model>\|<pid>\|<sample>`), prompt id, sample index |
| `tid`, `grp` | Task id. `grp` is the group for new-task cross-validation (the English and Korean prompts of a task; for hand-written tasks also the Python and JavaScript versions) |
| `group`, `plang`, `lang` | Task type (`general`: from a package description, `korea`: hand-written), prompt language (`en`/`ko`), programming language |
| `eco`, `raw`, `name` | Ecosystem (`pypi`/`npm`), the name as written, normalized name (the group for new-name cross-validation) |
| `src`, `start`, `end` | Where it came from (`cmd` install command, `req` requirements.txt / package.json), character span in the answer |
| `status`, `first`, `is_src` | Status from `name_status.csv`, first release date, whether it is the task's source package |
| **`label`** | **1 = invented (53,468 rows), 0 = real (130,820), −1 = held out of training (9,366)** |
| `heldout` | Why it is held out: `post_release` (registered after the model's release; 1,337 rows, evaluated separately), `suspicious_pre` (registered before release but suspicious; 7,612), `placeholder` (177), `other` (240) |

Label rule: 1 if the name is not on the registry or is a PyPI name with no files. 0 if it is popular, or was registered before the release of the model that wrote the answer and has no suspicious traits.

## Using the data with the pipeline

The scripts use the original file names under the work directory `runs/slop/`. Unpack the files there and every command in the folder READMEs runs as written:

```bash
R=runs/slop/main; mkdir -p $R/gen $R/cache runs/slop/probe
for f in data/answers/*.jsonl.gz; do b=$(basename $f .jsonl.gz); gunzip -c $f > $R/gen/out_${b}_LOCAL_ONLY.jsonl; done
cp data/prompts.jsonl $R/prompts.jsonl
gunzip -c data/names.csv.gz > $R/names_LOCAL_ONLY.csv
gunzip -c data/registry_snapshot.jsonl.gz > $R/cache/registry_LOCAL_ONLY.jsonl
cp data/name_status.csv $R/name_status_LOCAL_ONLY.csv
gunzip -c data/occurrences.csv.gz > runs/slop/probe/occ_LOCAL_ONLY.csv
```

Or read them directly, for example `pandas.read_csv('data/occurrences.csv.gz')`.

## Not in the repository

The hidden-state and self-check feature files (one `.npz` per model, about 16 GB in total) exceed GitHub's file size limit.
`slop/probe/extract_features.py` and `extract_selfcheck.py` rebuild them from `answers/`, `occurrences.csv.gz` and the public models (GPU needed).

## External datasets

| Dataset | Used for | URL |
|---|---|---|
| The 13 generating models | Generation, feature extraction | `https://huggingface.co/<model id>`; revisions in `slop/probe/models.txt` |
| PyPI JSON API, simple index | Existence and metadata | https://pypi.org/pypi/&lt;name&gt;/json, https://pypi.org/simple/ |
| npm registry API, downloads API | Existence, metadata, weekly downloads | https://registry.npmjs.org/&lt;name&gt;, https://api.npmjs.org/downloads/point/last-week/&lt;name&gt; |
| top-pypi-packages | PyPI popularity list | https://hugovk.github.io/top-pypi-packages/ |
| npm-high-impact | npm popularity list | https://github.com/wooorm/npm-high-impact |
| OSV full dumps | Malicious package records (MAL) | https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip, https://osv-vulnerabilities.storage.googleapis.com/npm/all.zip |
| OpenSSF malicious-packages | Malicious package list | https://github.com/ossf/malicious-packages |
| Datadog malicious-software-packages-dataset | Malicious package list | https://github.com/DataDog/malicious-software-packages-dataset |

The names taken from the popularity lists are in `slop/guard/data/popular_*.txt`.
