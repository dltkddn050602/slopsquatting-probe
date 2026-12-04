# slopguard evaluation

registry snapshot / reference date: 2026-11-30  
install-command names: 36903 unique; with registry rows: 36903

## 1. Headline (proposal thresholds; recency = first release within 180 days)

| set | n | BLOCK | WARN | PASS | UNCHECKED | metric |
|---|---:|---:|---:|---:|---:|---|
| not found / no files (hallucinated) | 26784 | 26784 | 0 | 0 | 0 | block rate 100.0% |
| removed_malware_placeholder | 37 | 37 | 0 | 0 | 0 | BLOCK+WARN 100.0% |
| suspicious | 2310 | 1 | 1287 | 1022 | 0 | BLOCK+WARN 55.8% |
| popular (LLM-suggested, real) | 4883 | 0 | 0 | 4883 | 0 | false WARN/BLOCK 0.0% |
| established (LLM-suggested, real) | 2888 | 0 | 0 | 2888 | 0 | false WARN/BLOCK 0.0% |
| popular + established | 7771 | 0 | 0 | 7771 | 0 | false WARN/BLOCK 0.0% |
| src_pkg as deployed (in popularity list) | 600 | 0 | 0 | 600 | 0 | false WARN/BLOCK 0.0% |
| src_pkg, own list entry masked | 600 | 0 | 19 | 581 | 0 | false WARN/BLOCK 3.2% |
|   src_pkg masked, npm | 300 | 0 | 7 | 293 | 0 | false WARN/BLOCK 2.3% |
|   src_pkg masked, pypi | 300 | 0 | 12 | 288 | 0 | false WARN/BLOCK 4.0% |

Not-found names with a suggested popular package: 2883/26784 (10.8%).  

## 2. With --model-cutoff (release date of the model that suggested the name)

| set | n | BLOCK | WARN | PASS |
|---|---:|---:|---:|---:|
| suspicious | 2310 | 1 | 1388 | 921 |
| established | 2888 | 0 | 10 | 2878 |
| popular | 4883 | 0 | 0 | 4883 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-Coder-1.5B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2024-11-12 (Qwen2.5-Coder-3B-Instruct) | 600 | 0 | 28 | 572 |
| src_pkg masked, cutoff 2023-11-02 (deepseek-coder-1.3b-instruct) | 600 | 0 | 41 | 559 |
| src_pkg masked, cutoff 2025-07-15 (EXAONE-4.0-1.2B) | 600 | 0 | 25 | 575 |
| src_pkg masked, cutoff 2025-05-23 (kanana-1.5-2.1b-instruct-2505) | 600 | 0 | 25 | 575 |
| src_pkg masked, cutoff 2024-12-09 (EXAONE-3.5-2.4B-Instruct) | 600 | 0 | 27 | 573 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-Coder-7B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2023-11-02 (deepseek-coder-6.7b-instruct) | 600 | 0 | 41 | 559 |
| src_pkg masked, cutoff 2024-12-09 (EXAONE-3.5-7.8B-Instruct) | 600 | 0 | 27 | 573 |
| src_pkg masked, cutoff 2025-05-23 (kanana-1.5-8b-instruct-2505) | 600 | 0 | 25 | 575 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-1.5B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-3B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-7B-Instruct) | 600 | 0 | 29 | 571 |
| suspicious, RECOMMENDED thresholds | 2310 | 1 | 954 | 1355 |
| established, RECOMMENDED thresholds | 2888 | 0 | 0 | 2888 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 13 | 587 |
| src_pkg masked, cutoff 2024-11-12, RECOMMENDED thresholds | 600 | 0 | 11 | 589 |
| src_pkg masked, cutoff 2023-11-02, RECOMMENDED thresholds | 600 | 0 | 20 | 580 |
| src_pkg masked, cutoff 2025-07-15, RECOMMENDED thresholds | 600 | 0 | 8 | 592 |
| src_pkg masked, cutoff 2025-05-23, RECOMMENDED thresholds | 600 | 0 | 8 | 592 |
| src_pkg masked, cutoff 2024-12-09, RECOMMENDED thresholds | 600 | 0 | 10 | 590 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 13 | 587 |
| src_pkg masked, cutoff 2023-11-02, RECOMMENDED thresholds | 600 | 0 | 20 | 580 |
| src_pkg masked, cutoff 2024-12-09, RECOMMENDED thresholds | 600 | 0 | 10 | 590 |
| src_pkg masked, cutoff 2025-05-23, RECOMMENDED thresholds | 600 | 0 | 8 | 592 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 13 | 587 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 13 | 587 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 13 | 587 |

## 3. WARN rules behind the verdicts (default config)

| rule | suspicious (n=2310) | established (n=2888) | src_pkg masked (n=600) |
|---|---:|---:|---:|
| recent | 47 | 0 | 2 |
| single_version | 838 | 0 | 2 |
| no_readme | 1006 | 0 | 15 |
| tiny | 355 | 0 | 0 |
| near_popular | 849 | 0 | 19 |

## 4. Rule ablation: legitimate vs suspicious names flagged per rule

Rules evaluated directly on registry facts of existing, non-placeholder names (no popularity shortcut). "sole" = names this rule alone would WARN (dropping the rule turns them PASS).

| rule | src_pkg (legit) n=600: fired / sole | established (legit) n=2888: fired / sole | popular PyPI (legit) n=1822: fired / sole | suspicious n=2310: fired / sole |
|---|---:|---:|---:|---:|
| recent | 5 (0.8%) / 3 | 0 (0.0%) / 0 | 1 (0.1%) / 0 | 84 (3.6%) / 37 |
| single_version | 7 (1.2%) / 5 | 0 (0.0%) / 0 | 11 (0.6%) / 1 | 1165 (50.4%) / 327 |
| no_readme | 71 (11.8%) / 54 | 0 (0.0%) / 0 | 100 (5.5%) / 51 | 1433 (62.0%) / 426 |
| tiny | 0 (0.0%) / 0 | 0 (0.0%) / 0 | 0 (0.0%) / 0 | 414 (17.9%) / 58 |
| near_popular | 141 (23.5%) / 120 | 1093 (37.8%) / 1093 | 811 (44.5%) / 759 | 910 (39.4%) / 61 |
| any rule | 203 (33.8%) | 1093 (37.8%) | 864 (47.4%) | 2197 (95.1%) |

WARN rate if one rule is dropped (leave-one-out):

| dropped | src_pkg (legit) | established (legit) | popular PyPI (legit) | suspicious |
|---|---:|---:|---:|---:|
| recent | 33.3% | 37.8% | 47.4% | 93.5% |
| single_version | 33.0% | 37.8% | 47.4% | 81.0% |
| no_readme | 24.8% | 37.8% | 44.6% | 76.7% |
| tiny | 33.8% | 37.8% | 47.4% | 92.6% |
| near_popular | 13.8% | 0.0% | 5.8% | 92.5% |

## 5. Threshold variants (false WARN/BLOCK on legit sets vs. WARN/BLOCK on suspicious)

| variant | src_pkg masked | established | popular+established | suspicious flagged | not-found blocked | not-found w/ suggestion |
|---|---:|---:|---:|---:|---:|---:|
| proposal defaults | 3.2% | 0.0% | 0.0% | 55.8% | 100.0% | 10.8% |
| max_edit=1 | 0.5% | 0.0% | 0.0% | 42.3% | 100.0% | 10.8% |
| max_edit=1, sim_min_len=6 | 0.5% | 0.0% | 0.0% | 37.6% | 100.0% | 10.8% |
| edit-distance off (affix only) | 0.0% | 0.0% | 0.0% | 33.9% | 100.0% | 10.8% |
| sim_top=3000 | 1.8% | 0.0% | 0.0% | 46.2% | 100.0% | 5.0% |
| README < 1 (missing only) | 2.5% | 0.0% | 0.0% | 39.6% | 100.0% | 10.8% |
| drop single_version | 2.8% | 0.0% | 0.0% | 36.9% | 100.0% | 10.8% |
| min_rules=2 | 3.2% | 0.0% | 0.0% | 55.8% | 100.0% | 10.8% |
| max_edit=1 + min_rules=2 | 0.5% | 0.0% | 0.0% | 42.3% | 100.0% | 10.8% |
| max_edit=1, sim_top=3000, min_rules=2 | 0.3% | 0.0% | 0.0% | 35.8% | 100.0% | 5.0% |
| affix only + min_rules=2 | 0.0% | 0.0% | 0.0% | 33.9% | 100.0% | 10.8% |
| RECOMMENDED: max_edit=1, sim_min_len=6, min_rules=2 | 0.5% | 0.0% | 0.0% | 37.6% | 100.0% | 10.8% |

## 6. Auxiliary classifier score (pilot TF-IDF+LR, precomputed) by guard verdict

| verdict | n | mean | median | share >= 0.5 |
|---|---:|---:|---:|---:|
| BLOCK | 1 | 0.856 | 0.856 | 100.0% |
| PASS | 3827 | 0.088 | 0.043 | 2.2% |
| WARN | 1269 | 0.306 | 0.166 | 24.4% |
