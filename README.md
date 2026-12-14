<div align="center">

# Screening AI-Recommended Packages Before Installation

**Detecting invented package names from a local LLM's hidden states**

*Trust what the model knows. Verify what it doesn't.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.x-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-logistic%20regression-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/data-152k%20answers%20%C2%B7%20194k%20labels-2A78D6)

AI and Security Technology · Final Project · December 2026

</div>

<p align="center"><img src="results/figures/slides/slide6_method.png" width="900" alt="Example: for a flake8 complexity task, 10 of 13 models answer pip install flake8-complexity, a package that does not exist. Method overview: the same model's hidden states are read while it writes the package name and when it is asked whether the package exists; two logistic-regression probes are combined by a stage-2 logistic regression, and names scoring above the 10%-false-warning threshold get a warning."></p>

<div align="center">

| **93%** | **85%** | **75%** |
|:---:|:---:|:---:|
| of popular packages pass with no warning | of invented package names get a warning | of recommendations with later-registered names get a warning |

<sub>Package names never seen in training · average over 13 models · threshold set so that 10% of real packages get a warning</sub>

</div>

## TL;DR

- **Problem.** Coding LLMs put packages that do not exist into install commands. An attacker who registers such a name first gets their code run by every developer or coding agent that follows the AI's command (*slopsquatting*).
- **Local LLMs do it more.** Ten 1–8B models that companies can deploy in-house put a nonexistent package into **20.8–48.1%** of their answers.
- **Registry checks miss it.** **393** names the models recommended did not exist at the model's release and were registered later; 2 are now flagged as malicious. Such names pass any "does it exist?" check.
- **Our detector reads the model, not the registry.** It reads the same model's hidden states twice, while it writes the name and when it is asked whether the package exists, and combines the two probe scores. The package-name string and registry data are not inputs.
- **Result.** On names unseen in training it flags **84.7%** of invented names (AUROC 0.952) and **75.5%** of later-registered names, while **93%** of popular packages pass.

## The problem: slopsquatting

<p align="center"><img src="results/figures/slides/slide2_slopsquatting.png" width="900" alt="Attack path in four steps: the AI writes an install command; the name does not exist; an attacker registers it; the developer installs malware. Real case: huggingface-cli, a name AI models kept recommending, was registered by a researcher as an empty package and downloaded more than 15,000 times in three months."></p>

Anyone can publish a new name on PyPI or npm for free, and install scripts run with the user's permissions. Depending on their settings, coding agents run `pip install` and `npm install` themselves, without a human reading the command first.

## Local LLMs invent packages more often

<p align="center"><img src="results/figures/slides/slide3_local_models.png" width="900" alt="21–48% of answers include at least one package that does not exist. Bar chart per model, from 48.1% (EXAONE-3.5-2.4B) to 20.8% (Qwen2.5-Coder-7B); 10 local models, 800 coding tasks in English and Korean, 80,000 answers."></p>

Companies that cannot send code to an external API deploy open models on their own servers, and those models are small. We asked 10 local models 800 coding tasks in English and Korean (5 answers per prompt per model).

- General-purpose Qwen2.5-Instruct models of the same sizes (control) scored 26.0–31.8%. Code specialization lowers the rate by 5.3–6.6 points but does not remove it.
- The task set leans on less-known packages (popularity rank about 1,000–15,000) and Korea-specific tasks, so everyday rates are likely lower.

## A registry check is not enough

<p align="center"><img src="results/figures/slides/slide4_registry_check.png" width="900" alt="Three checks compared. Registry lookup: passes once an attacker registers the name. Package metadata: an attacker can fake all of it. What the model knows: whether the model saw this name in training, which an attacker cannot change."></p>

The 393 later-registered names account for 1,337 recommendations across the 13 models. What the attacker cannot change is **whether the model saw the name during training**. That is the signal we read.

## Method: read the model twice

| | ① While writing the name | ② When asked about the name (self-check) |
|---|---|---|
| **Input** | The model's own answer, cut right after the package name | `Is there a package named X on PyPI? Answer with Yes or No only.` |
| **Features** | Hidden state of one middle layer at the name tokens + 32 token-probability features (log-prob, entropy, rank of the name tokens and their neighbours) | Hidden state of the same layer at the answer position + Δ = log P(Yes) − log P(No) |
| **Probe** | Logistic regression (strong L2) → score s₁ | Logistic regression → score s₂ |
| **Extra cost** | None: the states are computed while the answer is generated | One forward pass per unique name, no generation |

**Combination (stacking).** A stage-2 logistic regression learns s = a·s₁ + b·s₂ + c. Its training scores are inner 3-fold out-of-fold scores, so the weights are not pulled toward a probe that overfits. A name gets a warning when s ≥ τ, the 90th percentile of real-package scores (10% false warnings). It is a prompt to verify, not a block.

**Per model.** Hidden states differ across models (1,536–4,096 dimensions), so every generating model gets its own probes. Labels come from registry lookups automatically, and training both probes and the combiner, cross-validation included, takes about 3–21 minutes per model on CPU.

## Results

<p align="center"><img src="results/figures/slides/slide7_results.png" width="900" alt="Known to the model, install: 93% of popular packages pass with no warning. Unknown to the model, verify: 85% of invented names get a warning; 75% of 1,337 recommendations with later-registered names get a warning. Invented names flagged by signal: while writing, output only 53%, plus hidden state 83%; self-check, output only 62%, plus hidden state 81%; both combined 85%."></p>

Average over 13 models, 5-fold cross-validation per model. *New task*: test prompts never seen in training. *New name*: test package names never seen in training (stricter; the headline numbers).

| Detector | AUROC (new task / new name) | Detection at 10% false warnings | Detection at 5% false warnings | Later-registered names warned (10% / 5%) |
|---|---|---|---|---|
| Hidden-state probe ① | 0.955 / 0.946 | 85.8% / 82.8% | 73.8% / 70.6% | 73.1% / 56.9% |
| **① + self-check ② (final)** | **0.960 / 0.952** | **87.6% / 84.7%** | **76.2% / 73.1%** | **75.5% / 61.0%** |

- **Where the false warnings go.** At 10% overall, popular packages get a warning 7.1% of the time and less-known real packages 39.6%. That is intended: if the model barely knows a package, checking it once before installing is reasonable.
- **Against metadata rules.** At a matched false-warning level of about 22% on less-known packages (19,359 recommendations), metadata rules warn on 39% of later-registered names and the final detector on 61%.
- **Dropped: repetition signals.** Adding whether the same name recurs across samples and models raises detection to 88.5%, but needs many generations and 12 other models per prompt, and does not raise the warning rate on later-registered names.

### What each part contributes (ablation)

Detection at 10% false warnings, new-name split, 13 models. Output probabilities alone catch about half of the invented names; reading the hidden state takes each signal above 80%.

| Signal | Detection | AUROC |
|---|---|---|
| ① token probabilities only | 52.7% | 0.843 |
| ① + hidden state (hidden-state probe) | 82.8% | 0.946 |
| ② raw Yes/No probability (untrained) | 62.0% | 0.879 |
| ② + hidden state (self-check probe) | 81.0% | 0.942 |
| **① + ② (final)** | **84.7%** | **0.952** |

The token-probability row re-selects layer and regularization inside every fold (`train_probe.py`); under the same protocol, hidden state alone gives 80.4% and ① gives 81.9%. Full table: [`results/4_final_detector/ablation.json`](results/4_final_detector/ablation.json).

### Do real and invented names separate in the hidden state?

<p align="center"><img src="results/figures/slides/slide5_hidden_state.png" width="900" alt="Left, schematic: known names such as requests and numpy point one way in the hidden state, invented names such as flake8-complexity another, with a logistic-regression boundary between them. Right, our data: held-out package names of one model along the direction learned by logistic regression, real names on the left and invented names on the right of the warning threshold."></p>

Right panel: Qwen2.5-Coder-7B, layer 19 of 28. Each dot is one package name the direction was not trained on (a sample is drawn).

- On all 742 held-out names, AUROC is 0.933. At the dashed threshold (10% of real training names warned), 8.0% of real names and 75.2% of invented names get a warning.
- Even unsupervised, the first principal component alone gives AUROC 0.79 ([`fig5_hidden_state_pca.png`](results/figures/fig5_hidden_state_pca.png)).
- This matches prior work [6, 7]: the hidden state separates what a model knows from what it does not, including entities it has never seen.

The figure uses a simplified one-model, per-name probe, so its numbers differ from the tables above. Every number in this README is mapped to its source file in [`results/README.md`](results/README.md).

## Where the detector fits

<p align="center"><img src="results/figures/slides/slide8_deployment.png" width="900" alt="Four steps: 01 the local LLM writes an answer with an install command; 02 the detector scores each name on the same model, with no external API; 03 an unknown name stops and asks; 04 existing install-time checks (registry, OSV). If an attacker pre-registers flake8-complexity, step 04 lets it through, but step 03 has already stopped it."></p>

1. **Local LLM** writes an answer with an install command.
2. **Detector** scores every package name with the same model, on the same server and GPU. No external API is called.
3. **Known names install as usual.** For an unknown name, the agent pauses and asks the developer to verify it.
4. **Existing install-time checks** (registry lookup, OSV malicious records) still run and handle the cases the model already knows, such as a hijacked popular package.

If an attacker pre-registers an invented name, step 4 lets it through; step 3 has already warned on 75% of such recommendations. The self-check pass is cheap: extracting it took 1.4–11.3 ms per name on one RTX 4090 (batches of 64, model loading included), and scores can be cached per name.

## Data

Everything the experiments used is in [`data/`](data/). [`data/README.md`](data/README.md) documents every file and column and lists the external datasets.

| Dataset | File |
|---|---|
| 1,600 coding prompts (800 tasks × English/Korean) | `data/prompts.jsonl` |
| 152,000 answers from the 13 models | `data/answers/<model>.jsonl.gz` |
| Package names extracted from the answers | `data/names.csv.gz` |
| PyPI/npm registry snapshot (2026-11-30) and per-name status | `data/registry_snapshot.jsonl.gz`, `data/name_status.csv` |
| **193,654 labeled rows the detectors were trained and evaluated on** | `data/occurrences.csv.gz` |

The hidden-state and self-check feature files (about 16 GB) exceed GitHub's file size limit; `slop/probe/extract_features.py` and `extract_selfcheck.py` rebuild them from the data above and the public models.

## Repository layout

```
.
├── data/                       all datasets (see data/README.md)
├── slop/
│   ├── experiment/             1. prompts → generation → name extraction → registry and OSV lookups → analysis
│   ├── guard/                  2. slopguard: install-time rules (registry, metadata, OSV, registered after the model)
│   ├── probe/                  3. hidden-state probe, self-check probe, final detector: training and evaluation
│   └── figs/                   figure sources (TikZ, matplotlib)
└── results/                    aggregate results
    ├── 1_package_hallucination/    how often each model invents packages, repetition, later registrations
    ├── 2_install_guard/            install-time rules
    ├── 3_hidden_state_probe/       probe training logs and final weights
    ├── 4_final_detector/           final detector, 13 models
    ├── 5_probe_and_rules/          probe combined with metadata rules
    └── figures/
```

## Setup and reproduction

| | |
|---|---|
| **Generating models** | Qwen2.5-Coder 1.5B/3B/7B, DeepSeek-Coder 1.3B/6.7B, EXAONE-3.5 2.4B/7.8B, EXAONE-4.0 1.2B, Kanana-1.5 2.1B/8B; control: Qwen2.5-Instruct 1.5B/3B/7B. Exact revisions in `slop/probe/models.txt` |
| **Tasks** | 600 tasks from the one-line descriptions of PyPI/npm packages (popularity rank about 1,000–15,000) with the name removed, and 200 hand-written tasks |
| **Generation** | Temperature 0.7, top-p 0.95, up to 384 tokens; 10 samples per prompt (1–3B) or 5 (7–8B and control); 152,000 answers |
| **Labels** | Registry lookups on 2026-11-30. Invented = not on the registry, or a PyPI name with no files. Real = popular, or registered before the model's release with no suspicious traits |
| **Evaluation** | 5-fold cross-validation per generating model, grouped by task (new task) or by name (new name) |

```bash
pip install -r requirements.txt
```

1. **`slop/experiment/`**: `make_prompts.py` → `gen.py` (GPU) → `extract.py` → `registry_check.py`, `osv_index.py` → `score.py` → `analyze.py`
2. **`slop/guard/`**: `eval_guard.py` evaluates the install-time rules; `slopguard.py` also works as a standalone CLI.
3. **`slop/probe/`**: `occurrences.py` → `extract_features.py` (GPU) → `train_probe.py` → `extract_selfcheck.py` (GPU) → `improve_all.py` → `summarize_all.py`

The GPU is needed only for generation and feature extraction; probes are trained and evaluated on CPU. Each folder's README has the exact commands, and `data/README.md` shows how to put the released data back into the pipeline.

## Safety

- No package was installed, imported or executed. Registries were only queried for metadata.
- Registry responses are untrusted data; every script that reads them runs with `python -I`.
- The datasets list package names that models invented, and many are still unregistered. Do not install or register them.

## References

Numbers [1]–[7] match the markers in the figures and the slides.

1. Gooding, S. (2025). *The Rise of Slopsquatting: How AI Hallucinations Are Fueling a New Class of Supply Chain Attacks.* Socket.
2. Lanyado, B. (2024). *Diving into AI Package Hallucinations.* Lasso Security.
3. The Register (2024, March 28). *AI bots hallucinate software packages and devs download them.*
4. Spracklen, J. et al. (2025). *We Have a Package for You! A Comprehensive Analysis of Package Hallucinations by Code Generating LLMs.* USENIX Security.
5. OpenSSF. *malicious-packages: OSV records of malicious open-source packages.* https://github.com/ossf/malicious-packages
6. Azaria, A., & Mitchell, T. (2023). *The Internal State of an LLM Knows When It's Lying.* Findings of EMNLP.
7. Ferrando, J., Obeso, O., Rajamanoharan, S., & Nanda, N. (2025). *Do I Know This Entity? Knowledge Awareness and Hallucinations in Language Models.* ICLR.
8. Krishna et al. (2025). *Importing Phantoms: Measuring LLM Package Hallucination Vulnerabilities.*

Registry data comes from the PyPI JSON API and the npm registry API; [`data/README.md`](data/README.md) lists every external source.
