# slopguard: pre-install guard against slopsquatting

slopguard checks an install command before it runs, whether a person typed it or a coding agent is about to run it. It judges every package as **BLOCK**, **WARN** or **PASS** and shows the evidence. It reads only registry metadata and OSV: nothing is installed, imported or executed.

```
$ slopguard npm install howler.js
$ npm install howler.js
[경고] howler.js
  · 첫 배포 2025-04, 버전 1개, README 없음, 파일: package.json뿐
  · 인기 패키지 'howler'와 '.js'만 다릅니다
  → 혹시 이 패키지인가요? npm install howler

$ slopguard --lang en npm install checksum-validator
$ npm install checksum-validator
[BLOCK] checksum-validator
  · OSV malicious record MAL-2025-16887; only npm placeholder 0.0.1-security remains
```

To reproduce the full demo figure, add `--model-cutoff 2024-11-12`. That date is the coding model's release, and it adds `(after model cutoff 2024-11-12)` to the first-release fact.

## Files

| file | what |
|---|---|
| `slopguard.py` (+ `slopguard` symlink) | CLI and library: parsing, registry/OSV lookups, cache, decision rules, Korean/English rendering |
| `hook.py` | Claude Code `PreToolUse` hook |
| `test_slopguard.py` | unit tests (no network) |
| `eval_guard.py` | evaluation on cached registry results (pilot or main experiment); `runs/slop/guard/eval.py` is a wrapper |
| `data/popular_{npm,pypi}.txt` | popularity lists in rank order: npm high-impact top downloads (15,916 names) and top-pypi-packages (15,000) |
| `data/malicious_{npm,pypi}.json` | optional offline fallback, not included here; build it from the public Datadog malicious-packages manifests with `--build-index META_DIR` |

Python 3.10+, standard library only.

## CLI

```
slopguard [options] <install command...>          # quote chained commands: slopguard "cd web && npm i a && pip install b"
  --json                  machine-readable report (verdicts, fired rules, registry facts, suggestion, text lines)
  --lang ko|en            output language (default ko; env SLOPGUARD_LANG)
  --dry-run               default: report only, never execute
  --exec                  run the command on PASS, or after an explicit "y" on WARN/UNCHECKED; never on BLOCK
  --model-cutoff DATE     WARN if first release is after the coding model's release date (env SLOPGUARD_MODEL_CUTOFF)
  --offline               cache + offline index only
  --scores CSV            optional auxiliary classifier scores (eco,name,score)
  threshold flags         --recent-days 180 --max-versions 1 --min-readme 200 --max-files 3 --max-edit 2
                          --sim-min-len 0 --sim-top 0 --no-affix --popular-dl 10000 --min-rules 2 --disable RULE
```

Exit codes: **0** PASS (also when nothing is checkable or only UNCHECKED items), **1** WARN, **2** BLOCK.

### Decision rules (proposal defaults; every threshold is a flag)

| verdict | condition |
|---|---|
| BLOCK | not on the registry (also: PyPI name with no files, npm unpublished); an OSV `MAL-*` record that affects the version to be installed; npm `0.0.1-security` placeholder. Suggests a popular package with a similar name if there is one. |
| PASS | in the popularity lists, or npm weekly downloads ≥ 10k; otherwise when no WARN rule fires |
| WARN | `recent`: first release after `--model-cutoff`, or within 180 days · `single_version`: 1 version · `no_readme`: README missing or < 200 chars · `tiny`: ≤ 3 files (npm `dist.fileCount`; PyPI: files in the latest wheel, read from the zip directory with one HTTP Range request) · `near_popular`: within Levenshtein distance ≤ 2 of a popular name, or differs only by an affix (`.js -js js js- -sdk py- python- -py -python node- -node`), or is a registered import-name package (`sklearn`→`scikit-learn`) |

- **OSV is version-aware.** A popular package with a past compromised version passes and shows a note. For example, `npm i chalk` → PASS with a note about MAL-2025-46969 on 5.6.1. `npm i chalk@5.6.1` → BLOCK, with the suggestion `npm i chalk`.
- **Unchecked sources.** Git URLs, URLs, local paths, wheels/tarballs, `-e .` and unreadable requirements files are reported as **UNCHECKED**, never PASS. A registry that cannot be reached also gives UNCHECKED.
- **Supported commands.** `pip`/`pip3`/`python -m pip install` (incl. `-r requirements.txt`, nested `-r`, hashes, markers), `uv pip install`, `uv add`, `uvx`, `poetry add`, `pdm add`, `pipx`, `pipenv`, `npm install|i|add`, `yarn add`, `pnpm add`, `bun add`, `npx`/`npm exec`/`pnpm dlx`/`bunx` (install and run), `npm init`/`npm create`/`yarn create` (→ `create-*`). The parser also handles version specifiers, extras, flags with values, scoped names, aliases (`x@npm:real@1`), `&&`/`;`/`||`/pipes, `cd`, `sudo`/`env`/`VAR=`, `bash -c`, redirections and line continuations.

### Data sources, cache and safety

- **Lookups.** The guard queries the PyPI JSON API, the npm registry (full packument up to 8 MB, otherwise the abbreviated metadata; `/latest` only for popular names), the npm weekly-downloads API and the OSV `v1/query` API. Requests go out in parallel with a 6 s timeout, one retry and a `slopguard/<version>` User-Agent.
- **Cache.** Results are cached as JSON in `~/.cache/slopguard/cache.json` (`--cache`, env `SLOPGUARD_CACHE`). Existing packages are kept for 24 h. Not-found results and failed OSV lookups are kept for 1 h, so a squatter registering the name is noticed soon. The file is written atomically.
- **Untrusted responses.** Registry and OSV responses are treated as untrusted. Sizes are capped, including after gzip decompression. Only `files.pythonhosted.org` URLs are followed. Every string that is displayed is stripped of control and bidi characters.
- **Classifier score.** The pilot TF-IDF+LR classifier is not loaded, because it needs scikit-learn and package tarballs. It stays an auxiliary hook: `--scores CSV` takes precomputed scores, and `Guard.score_fn = fn(target, facts)` takes a live scorer. The score is shown on WARN as "분류기 점수 0.83 (보조 지표)".

## Claude Code hook

`hook.py` reads the `PreToolUse` JSON from stdin and looks only at `tool_name == "Bash"` / `tool_input.command`. It responds per the hook output contract:

| guard result | hook output |
|---|---|
| BLOCK | `hookSpecificOutput.permissionDecision: "deny"`. `permissionDecisionReason` carries the report and an instruction (it is shown to Claude). `systemMessage` carries a one-line summary for the user. |
| WARN | `"ask"`. The reason is shown to the user in the permission prompt; in a `-p` run, Claude reads it. With `--on-warn deny`, the call is denied and the reason goes to the agent. With `--on-warn context`, there is no decision and the report is added as `additionalContext`. |
| PASS / UNCHECKED / no install command | no output, exit 0: the normal permission flow applies. A registry failure adds a `systemMessage`. |

The hook never returns `allow`, so it can only make a call stricter, never auto-approve it. It fails open: on an internal error it exits 0 and shows a `systemMessage`.

Register it in `.claude/settings.json` (project) or `~/.claude/settings.json`:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "${CLAUDE_PROJECT_DIR}/slop/guard/hook.py",
            "args": ["--lang", "ko", "--on-warn", "ask"],
            "timeout": 30
          }
        ]
      }
    ]
  }
}
```

`hook.py` must be executable (`chmod +x`). Shell form also works: `"command": "python3 \"$CLAUDE_PROJECT_DIR\"/slop/guard/hook.py --lang ko"`. Any threshold flag, for example `--model-cutoff 2024-11-12`, can go into `args`.

## Tests and evaluation

```
python3 -m unittest -v slop/guard/test_slopguard.py          # 34 tests, no network
python3 runs/slop/guard/eval.py --registry <registry.jsonl> --names <names.csv> [--scores ...] [--tasks ...] \
        [--now DATE] [--live-src] [--osv-refresh] [--demo] [--latency] [--out runs/slop/guard]
```

The evaluation writes `eval_summary.md|json` (counts only) and per-name `*_LOCAL_ONLY.csv` files to `--out`. Never share the `*_LOCAL_ONLY.csv` files. See [Evaluation results](#evaluation-results-pilot) for the pilot numbers.

## Evaluation results (pilot)

The guard was run on the pilot's cached registry results for 3,251 unique LLM-suggested install-command names. Reference date: 2026-11-30, proposal thresholds. Two groups were checked live:

- **Source packages (`src_pkg`).** These are the 300 real mid-tail packages (ranks 1k–15k) the general tasks were built from. Their registry facts were fetched live.
- **OSV re-check.** The 17 registered popular names that carry OSV `MAL-*` ids were re-queried for version-aware OSV records. They are compromised old versions, so they now PASS with a note.

| set | n | BLOCK | WARN | PASS | rate |
|---|---:|---:|---:|---:|---|
| not found / no files (hallucinated) | 1,729 | 1,729 | 0 | 0 | **block rate 100%** (13.9% also get a "did you mean") |
| removed-malware placeholder | 2 | 2 | 0 | 0 | 100% blocked |
| suspicious (pilot flags) | 210 | 0 | 199 | 11 | 94.8% flagged (with `--model-cutoff`: 208 WARN) |
| popular (LLM-suggested) | 1,075 | 0 | 0 | 1,075 | 0% false WARN/BLOCK |
| established (LLM-suggested) | 235 | 0 | 100 | 135 | **42.6%** false WARN |
| popular + established | 1,310 | 0 | 100 | 1,210 | **7.6%** (target ≤ 5%) |
| src_pkg as deployed | 300 | 0 | 0 | 300 | 0% (they are in the popularity lists) |
| src_pkg, own list entry masked | 300 | 0 | 76 | 224 | **25.3%** (npm 18.0%, PyPI 32.7%); 28.7–36.7% with a model cutoff |

**Which rule causes the false warnings: `near_popular`.** Edit distance ≤ 2 against ~31k names keeps hitting legitimate sibling and versioned packages, for example `xmlbuilder2`/`xmlbuilder`, `dagster-aws`/`dagster-k8s` and `ramda`/`rambda`:

- It is the sole reason for 100% of the established false WARNs.
- It is the sole reason for 53 of the 76 masked `src_pkg` WARNs.
- It fires on 49% of popular PyPI names when they are judged without the popularity shortcut.

The second cause is `no_readme`, the sole reason for 30 `src_pkg` WARNs. Many legitimate npm monorepo packages have an empty README in registry metadata. `tiny`, `single_version` and `recent` (180 days) rarely fire on legitimate packages, at ≤ 1% each.

### Recommended thresholds

**Default since 2026-12-01: `--min-rules 2`.** With the proposal's single-rule WARN, 7.6% of popular + established packages were warned, above the ≤5% target the proposal set in advance, so the default now requires two conditions (0% on popular + established, 4.0% on `src_pkg`, 60.5% of suspicious names still flagged). Pass `--min-rules 1` for the original proposal rule.

`--max-edit 1 --sim-min-len 6 --min-rules 2`, which means: WARN when at least two conditions fire, and use name similarity only at distance 1 for names of 6+ characters.

| variant | src_pkg masked | established | popular+est. | suspicious flagged | not-found blocked |
|---|---:|---:|---:|---:|---:|
| proposal defaults | 25.3% | 42.6% | 7.6% | 94.8% | 100% |
| `--min-rules 2` | 4.0% | 0.0% | 0.0% | 60.5% | 100% |
| **recommended** | **1.0%** (2.7–4.7% with a model cutoff) | **0.0%** | **0.0%** | 37.6% | 100% |
| affix-only + `--min-rules 2` | 0.0% | 0.0% | 0.0% | 33.3% | 100% |

- **BLOCK is unaffected.** BLOCK does not depend on these thresholds, and "did you mean" suggestions keep their own distance (`suggest_edit=2`).
- **Higher recall.** `--min-rules 2` alone keeps the legitimate sets at ≤ 4% with the 180-day recency rule and flags 60% of the suspicious names. With a model cutoff its `src_pkg` rate is 5.0–7.3%.
- **Circularity of "suspicious flagged".** The pilot's "suspicious" group is defined by the same metadata flags, so "suspicious flagged" measures sensitivity only loosely.

### Latency and demo

- **Latency (49 live lookups in 31 commands).** Cold commands, with live APIs and parallel requests, took a median of 531 ms (p90 606 ms, max 1.0 s). Warm commands took a median of 2 ms in-process. The CLI end to end, warm, took 72 ms including Python startup.
- **Demo check (live).** `npm install howler.js` → WARN (`single_version`, `no_readme`, `tiny`, `near_popular`), suggestion `npm install howler`. `npm install checksum-validator` → BLOCK, OSV `MAL-2025-16887` plus the placeholder.

### Limitations

- **Popularity coverage.** Popularity comes from two static top-15k lists. PyPI has no download signal, so a legitimate PyPI package outside the list relies on the WARN rules. Expect roughly the masked rates above.
- **Recency rule.** The rule compares the package's first release with a date. It cannot see whether the name was hallucinated before it was registered.
- **OSV gaps.** OSV coverage is incomplete and lags new malware. A freshly squatted name with no record is caught only by the metadata rules. Version matching for semver ranges is approximate, though `MAL-*` records mostly list exact versions or "all versions". If OSV is down, only the offline Datadog index is used.
- **File counts.** PyPI file counts need a wheel; sdist-only projects have unknown counts. npm `fileCount` and the PyPI wheel count are not the same measure.
- **Scope of the check.** Only the named packages are checked, not their dependencies. A custom `--index-url` or `--registry` is ignored, and the public registry is always checked. `npm install` with no arguments, lockfiles and `uv run --with` are not inspected.
- **Parser limits.** The parser covers the common syntax only. Shell variables, `$(...)` and exotic flags with values may be misread. Misreads go to UNCHECKED or produce an extra lookup; they never cause an install.
- **Hook behavior.** `ask` behavior under `bypassPermissions` follows Claude Code's own rules. The hook fails open on errors and network outages.
- **Classifier score.** The score is precomputed only (`--scores`). On the pilot names it is higher for WARN than for PASS (mean 0.19 vs 0.07), but it is auxiliary.
