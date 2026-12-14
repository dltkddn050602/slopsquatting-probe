# Probe: detecting made-up package names from the generating model's hidden states

A registry check blocks names that do not exist, but it passes once an attacker registers a hallucinated name, and
metadata rules (README, versions, files) are easy to fake. The attacker controls the registry, not the generating
model. This directory trains detectors that read the **generating model's own hidden states** and flag package names
the model made up, including names that someone registered after the model's release.

**Final detector** (one per generating model): hidden-state probe (P12) + self-check probe (SC), combined by a stage-2
logistic regression. A name is flagged when its score reaches the 90th percentile of real-package scores (10% false
alarms on real packages). Results: `results/3_hidden_state_probe/` and `results/4_final_detector/`.

## Pipeline

| step | script (runner) | runs on | output (in the work dir) |
|---|---|---|---|
| 1. name occurrences + labels | `occurrences.py` | CPU | `occ_LOCAL_ONLY.csv` |
| 2. features while the model writes the name | `extract_features.py` (`run_extract.sh`) | GPU | `feats/<model>_LOCAL_ONLY.npz` |
| 3. hidden-state probe P12 and baselines | `train_probe.py` (`run_train.sh`) | CPU | `out/train_<model>.json`, `out/detector_<model>.npz`, `out/scores_<model>_LOCAL_ONLY.npz` |
| 4. self-check features | `extract_selfcheck.py` (`run_selfcheck.sh`) | GPU | `selfcheck/selfcheck_<model>_LOCAL_ONLY.npz` |
| 5. final detector P12 + SC, cross-validated | `improve_all.py` (`run_all.sh`) | CPU | `out_all/improve_all_<model>.json` |
| 6. average over the 13 models | `summarize_all.py` | CPU | `summary.json` |

Additional analyses:

| script | what |
|---|---|
| `improve.py` (`run_improve.sh`) | time-aware labels, learning curve, repetition signals on top of P12 |
| `extract_selfcheck_multi.py` + `improve_all2.py` (`MULTI=1 run_selfcheck.sh`, `run_all2.sh`) | four self-check questions (exists, popular, purpose, install command) instead of one; no gain |
| `repeat_stats.py` | how often each kind of name repeats across samples and models |
| `combine_rules.py` | probe flags x slopguard metadata rules (`slop/guard`) on registered, less-popular names |
| `evaluate_probe.py` | bootstrap CIs, cross-model transfer and breakdowns for the train_probe.py detectors |
| `ablation.py` | which signals the detector needs: token probabilities only, hidden state only, Yes/No probability only, ... (`results/4_final_detector/ablation.json`) |
| `../figs/hidden_state_plot.py` | real vs made-up names in one model's hidden state (PCA and the learned direction; `results/figures/fig5_*`) |
| `flag.py`, `demo.py` | score the names in a single answer with a saved P12 detector (`flag_names`); the self-check step is not wired in yet |

`models.txt` lists the 13 generating models with the Hugging Face revisions used for generation.

## Method

**Occurrences.** One row per (answer, ecosystem, name) for names in install commands, requirements.txt and package.json
(imports are not install names), at the first position in the answer.

**Labels** (registry snapshot 2026-11-30; release date = release of the model that wrote the answer):
- 1, made up: not on the registry, or a PyPI name with no files.
- 0, real: popular, or registered before the model's release and not suspicious.
- Held out, never trained on: names first registered after the model's release ("post-release"), suspicious names older
  than the model, removed-malware placeholders. Post-release names are evaluated separately.

**Hidden-state probe (P12).** The model reads the chat-formatted prompt and its stored answer again (teacher forcing,
no generation), cut right after the package name. Input = hidden state of one middle layer (chosen per model from
layers round(L*k/6), k = 1..5; mean or last name token) + 32 token-probability features (log-prob, entropy, rank and
top-1 of the name tokens and of the 2 tokens before / 1 after). Standardized logistic regression with strong L2.
The package-name string and registry data are not inputs.

**Self-check probe (SC).** The same model reads `Is there a package named `X` on PyPI/npm? Answer with Yes or No only.`
in its chat template. At the position right before the answer: hidden state of the same layer + log P(Yes) - log P(No).
One forward pass per unique name; nothing is generated or looked up.

**Stage 2.** Logistic regression on the two probe scores. Its training scores are inner 3-fold out-of-fold scores, so
no test information leaks.

**Evaluation.** 5-fold cross-validation per model, two ways: split A groups by task (test prompts never seen) and
split B groups by name (test names never seen). AUROC, detection rate at 5% and 10% false alarms on real packages,
warning rate on post-release names. The layer / pooling / C of P12 come from `train_probe.py`'s final configuration;
re-selecting them inside every fold lowers the split-B detection rate at 5% by 1.6 points (70.6% -> 69.0%).

**Dropped: repetition signals.** Same name in other samples of the prompt and in other models' answers (`improve.py`,
`ALL` in `improve_all.py`). They raise detection (84.7% -> 88.5% at 10% false alarms) but need several generations
and 12 other models per prompt, and do not raise the warning rate on post-release names (75.5% -> 74.8%).

## Run

```bash
R=runs/slop/probe
python -I slop/probe/occurrences.py runs/slop/main $R/occ_LOCAL_ONLY.csv        # reads registry data -> python -I

# work dir on a GPU machine: copy slop/probe/*, occ_LOCAL_ONLY.csv, data/prompts.jsonl, the generated answers
# (runs/slop/main/gen), and slop/guard/data/popular_*.txt into popular/
./run_extract.sh $(cut -d' ' -f1 models.txt)                                     # GEN_DIR=<generated answers>
./run_train.sh   $(cut -d' ' -f1 models.txt)
./run_selfcheck.sh                                                               # DELETE_WEIGHTS=1 to free disk
OUT=out_all ./run_all.sh
python summarize_all.py out_all out_all/summary.json

# extras
OUT=out_improve ./run_improve.sh
MULTI=1 ./run_selfcheck.sh && OUT=out_all2 ./run_all2.sh && python summarize_all.py out_all2 out_all2/summary.json improve_all2
python -I slop/probe/combine_rules.py                                           # from the repo root
python -I ablation.py out $R/occ_LOCAL_ONLY.csv out_all/summary.json out_all/ablation.json
python -I ../figs/hidden_state_plot.py feats/Qwen_Qwen2.5-Coder-7B-Instruct_LOCAL_ONLY.npz $R/occ_LOCAL_ONLY.csv 19 figs
```

Files with `LOCAL_ONLY` in the name are the working copies under `runs/` (gitignored). The released copies of the
answers, names and labels are in `data/` (see `data/README.md` for how to put them back in place). The feature
files (`feats/`, `selfcheck/`, about 16 GB) are not in the repository; steps 2 and 4 rebuild them.
