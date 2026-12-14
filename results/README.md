# Results

Every file here holds aggregate numbers. The raw data (answers, package names, labels) is in [`../data/`](../data/).
Registry states are from PyPI and npm lookups on 2026-11-30.

## Folders

### `1_package_hallucination/`: how often local models invent packages

| File | Content | Made by |
|---|---|---|
| `tables.md` | All tables of the main experiment: 6.1 prompt language × task type, 6.2 per model and size, 6.3 repetition of invented names, 6.4 names registered after the model's release, and the general-purpose Qwen control. 95% CIs are task-level bootstrap | `slop/experiment/analyze.py` |
| `results.json` | Every number in `tables.md`, machine-readable | same |
| `model_release_dates.json`, `model_release_dates_ctrl.json` | Model release dates, the cut-off for "registered after the model's release" | written by hand |

### `2_install_guard/`: install-time rules (slopguard)

| File | Content |
|---|---|
| `main/eval_summary.{md,json}` | Registry, metadata and OSV rules on the names recommended by the 10 local models |
| `main_ctrl/eval_summary.{md,json}` | The same for all 13 models, including the Qwen control |

Made by: `slop/guard/eval_guard.py`

### `3_hidden_state_probe/`: probes on the hidden state while the model writes the name

| File | Content |
|---|---|
| `train_<model>.json` | Training log per model: chosen layer, pooling and regularization (`final_cfg`), validation AUROC per layer, cross-validated AUROC per detector, warning thresholds |
| `detector_<model>.npz` | Final weights trained on all data (P1: token probabilities only, P2: hidden state only, P12: both). Ready for `slop/probe/flag.py`; contains no name strings |
| `summary-13-models.json` | Token-probability probe (P1) vs hidden-state probe (P12) over the 13 models |

Made by: `slop/probe/train_probe.py`

### `4_final_detector/`: final detector (hidden-state probe + self-check probe)

| File | Content |
|---|---|
| `summary.json` | **Final results, averaged over the 13 models.** See "Reading `summary.json`" below |
| `improve_all_<model>.json` | Raw results per model |
| `ablation.json` | What each part contributes. Token probabilities only (P1), hidden state only (P2), both (P12) and the output-probability baseline (B1) come from `train_probe.py` scores; raw Yes/No probability (SC0), self-check probe (SC) and final (P12+SC) come from `summary.json`. Per-model values included |
| `multi_question/` | Four self-check questions (exists, popular, purpose, install command) instead of one. No gain |
| `followup/improve_<model>.json` | Time-aware labels, learning curve, repetition signals |
| `followup/repeat_stats.json` | How often each kind of name repeats (invented, registered after release, less-known real, popular) |

Made by: `slop/probe/improve_all.py`, `improve_all2.py`, `improve.py`, `repeat_stats.py`, `summarize_all.py`, `ablation.py`

**Reading `summary.json`**
- First-level keys
  - `paper_*`: default labels (invented names vs real packages registered before the model's release)
  - `time_*`: names registered after the model's release also count as invented
  - `*_A`: new-task cross-validation, `*_B`: new-name cross-validation
- Second-level keys (detectors)
  - `P12`: hidden-state probe
  - `SC`: self-check probe, `SC0`: raw Yes/No probability, untrained
  - **`P12+SC`: final detector**
  - `ALL`, `P12+SC+cons`, `P12+cons+xmodel`: with repetition signals (dropped from the final method)
- Values
  - `auroc`
  - `tpr_fpr10`, `tpr_fpr5`: detection rate when 10% / 5% of real packages get a warning
  - `post_release_flag10`, `post_release_flag`: warning rate on names registered after the model's release (10% / 5%)
  - `established_flag10`, `popular_flag10`: false-warning rate on less-known real packages and on popular packages (10%)

### `5_probe_and_rules/`

| File | Content |
|---|---|
| `combo_rules_summary.json` | Warning rates of the hidden-state probe (5% false warnings) and the slopguard metadata rules, alone, OR-ed and AND-ed. Over 1,337 recommendations registered after release, 19,359 less-known packages registered before release and 119,073 popular-package recommendations |

Made by: `slop/probe/combine_rules.py`

### `figures/`

| File | Content |
|---|---|
| `slides/slide2_slopsquatting.png` … `slide8_deployment.png` | Figures cropped from slides 2–8 of the presentation, used in the top-level README. Reference markers [1]–[7] follow the README's reference list |
| `fig1_method_en.png`, `fig1_method_ko.png` | Method overview (source: `slop/figs/method_en.tex`, `method.tex`) |
| `fig2_attack.png` | How an invented name becomes a supply-chain attack (source: `slop/figs/attack.tex`) |
| `fig3_task_source.png` | Results by task type, programming language and prompt language (source: `slop/figs/task_source_plot.py`) |
| `fig4_models.png` | Share of answers with at least one invented package, per model (source: `slop/figs/models.tex`) |
| `fig5_hidden_state_direction.png`, `fig5_hidden_state_pca.png` | Real vs invented names in layer 19 of Qwen2.5-Coder-7B. The direction plot shows only names the direction was not trained on (source: `slop/figs/hidden_state_plot.py`) |

`fig1_method_ko.png`, `fig2_attack.png`, `fig3_task_source.png` and `fig4_models.png` have Korean labels; the slide crops and the rest are in English.

## Where each number comes from

| Number | File and location |
|---|---|
| 20.8–48.1% of answers contain an invented package, per model | `1_package_hallucination/tables.md` 6.2 |
| 80,000 answers compared (10 local models × 1,600 prompts × 5 samples) | `tables.md`, the "Answers" line at the top |
| Control Qwen2.5-Instruct 26.0–31.8%; Coder 5.3–6.6 points lower | `tables.md`, "Control" section, balanced table and (a) |
| 2,368 of 23,356 unique invented names recur in two or more models | `tables.md` 6.3 |
| 393 names registered after release (1,337 recommendations), 2 OSV malicious | `tables.md` 6.4 (10 local models: 346 names, 2 malicious) and the summary table at the end of the control section (13 models: 393 names, 1,337 recommendations) |
| Token probabilities only, AUROC 0.843 → with hidden state 0.942 (new name) | `3_hidden_state_probe/summary-13-models.json` |
| Final detector AUROC 0.960 / 0.952 | `summary.json` → `paper_A` / `paper_B` → `P12+SC` → `auroc` |
| Detection 87.6% / 84.7% at 10% false warnings, 76.2% / 73.1% at 5% | same place, `tpr_fpr10`, `tpr_fpr5` |
| 75.5% of later-registered names warned (61.0% at 5%) | `paper_B` → `P12+SC` → `post_release_flag10`, `post_release_flag` |
| Popular packages warned 7.1% (93% pass), less-known real packages 39.6% | `paper_B` → `P12+SC` → `popular_flag10`, `established_flag10` |
| Ablation: token probabilities 52.7%, Yes/No probability 62.0%, + hidden state 82.8% / 81.0%, final 84.7% | `4_final_detector/ablation.json` → `train_probe_nested.P1`, `improve_all_fixed` |
| Hidden-state figure: held-out AUROC 0.933, first principal component AUROC 0.79 | output of `slop/figs/hidden_state_plot.py` |
| Matched false-warning comparison with metadata rules: 39% vs 61% | `5_probe_and_rules/combo_rules_summary.json` (rules), `summary.json` → `post_release_flag` (detector) |
| With repetition signals: 88.5% / 78.4% | `paper_B` → `ALL` |
| Time-aware labels: AUROC 0.945, detection 81.8% | `time_B` → `P12+SC` |
| Learning curve, 25 / 50 / 100% of training names: 65.3 / 68.5 / 70.6% | `followup/improve_<model>.json` → `learning_curve_P12` |
| CPU training time per model, 3–21 minutes | `seconds` in `3_hidden_state_probe/train_<model>.json` + `4_final_detector/improve_all_<model>.json` |
| Self-check extraction, 1.4–11.3 ms per name | `seconds` and name count in the self-check feature files (`extract_selfcheck.py` output, not in the repository) |
