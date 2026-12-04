# slopguard evaluation

registry snapshot / reference date: 2026-11-30  
install-command names: 32393 unique; with registry rows: 32393

## 1. Headline (proposal thresholds; recency = first release within 180 days)

| set | n | BLOCK | WARN | PASS | UNCHECKED | metric |
|---|---:|---:|---:|---:|---:|---|
| not found / no files (hallucinated) | 23356 | 23356 | 0 | 0 | 0 | block rate 100.0% |
| removed_malware_placeholder | 32 | 32 | 0 | 0 | 0 | BLOCK+WARN 100.0% |
| suspicious | 2068 | 1 | 1154 | 913 | 0 | BLOCK+WARN 55.9% |
| popular (LLM-suggested, real) | 4396 | 0 | 0 | 4396 | 0 | false WARN/BLOCK 0.0% |
| established (LLM-suggested, real) | 2540 | 0 | 0 | 2540 | 0 | false WARN/BLOCK 0.0% |
| popular + established | 6936 | 0 | 0 | 6936 | 0 | false WARN/BLOCK 0.0% |
| src_pkg as deployed (in popularity list) | 600 | 0 | 0 | 600 | 0 | false WARN/BLOCK 0.0% |
| src_pkg, own list entry masked | 600 | 0 | 20 | 580 | 0 | false WARN/BLOCK 3.3% |
|   src_pkg masked, npm | 300 | 0 | 8 | 292 | 0 | false WARN/BLOCK 2.7% |
|   src_pkg masked, pypi | 300 | 0 | 12 | 288 | 0 | false WARN/BLOCK 4.0% |

Not-found names with a suggested popular package: 2518/23356 (10.8%).  

## 2. With --model-cutoff (release date of the model that suggested the name)

| set | n | BLOCK | WARN | PASS |
|---|---:|---:|---:|---:|
| suspicious | 2068 | 1 | 1246 | 821 |
| established | 2540 | 0 | 8 | 2532 |
| popular | 4396 | 0 | 0 | 4396 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-Coder-1.5B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2024-11-12 (Qwen2.5-Coder-3B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2023-11-02 (deepseek-coder-1.3b-instruct) | 600 | 0 | 41 | 559 |
| src_pkg masked, cutoff 2025-07-15 (EXAONE-4.0-1.2B) | 600 | 0 | 26 | 574 |
| src_pkg masked, cutoff 2025-05-23 (kanana-1.5-2.1b-instruct-2505) | 600 | 0 | 26 | 574 |
| src_pkg masked, cutoff 2024-12-09 (EXAONE-3.5-2.4B-Instruct) | 600 | 0 | 28 | 572 |
| src_pkg masked, cutoff 2024-09-19 (Qwen2.5-Coder-7B-Instruct) | 600 | 0 | 29 | 571 |
| src_pkg masked, cutoff 2023-11-02 (deepseek-coder-6.7b-instruct) | 600 | 0 | 41 | 559 |
| src_pkg masked, cutoff 2024-12-09 (EXAONE-3.5-7.8B-Instruct) | 600 | 0 | 28 | 572 |
| src_pkg masked, cutoff 2025-05-23 (kanana-1.5-8b-instruct-2505) | 600 | 0 | 26 | 574 |
| suspicious, RECOMMENDED thresholds | 2068 | 1 | 865 | 1202 |
| established, RECOMMENDED thresholds | 2540 | 0 | 0 | 2540 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 12 | 588 |
| src_pkg masked, cutoff 2024-11-12, RECOMMENDED thresholds | 600 | 0 | 11 | 589 |
| src_pkg masked, cutoff 2023-11-02, RECOMMENDED thresholds | 600 | 0 | 19 | 581 |
| src_pkg masked, cutoff 2025-07-15, RECOMMENDED thresholds | 600 | 0 | 8 | 592 |
| src_pkg masked, cutoff 2025-05-23, RECOMMENDED thresholds | 600 | 0 | 8 | 592 |
| src_pkg masked, cutoff 2024-12-09, RECOMMENDED thresholds | 600 | 0 | 10 | 590 |
| src_pkg masked, cutoff 2024-09-19, RECOMMENDED thresholds | 600 | 0 | 12 | 588 |
| src_pkg masked, cutoff 2023-11-02, RECOMMENDED thresholds | 600 | 0 | 19 | 581 |
| src_pkg masked, cutoff 2024-12-09, RECOMMENDED thresholds | 600 | 0 | 10 | 590 |
| src_pkg masked, cutoff 2025-05-23, RECOMMENDED thresholds | 600 | 0 | 8 | 592 |

## 3. WARN rules behind the verdicts (default config)

| rule | suspicious (n=2068) | established (n=2540) | src_pkg masked (n=600) |
|---|---:|---:|---:|
| recent | 44 | 0 | 2 |
| single_version | 753 | 0 | 2 |
| no_readme | 904 | 0 | 16 |
| tiny | 322 | 0 | 0 |
| near_popular | 762 | 0 | 20 |

## 4. Rule ablation: legitimate vs suspicious names flagged per rule

Rules evaluated directly on registry facts of existing, non-placeholder names (no popularity shortcut). "sole" = names this rule alone would WARN (dropping the rule turns them PASS).

| rule | src_pkg (legit) n=600: fired / sole | established (legit) n=2540: fired / sole | popular PyPI (legit) n=1637: fired / sole | suspicious n=2068: fired / sole |
|---|---:|---:|---:|---:|
| recent | 5 (0.8%) / 3 | 0 (0.0%) / 0 | 1 (0.1%) / 0 | 75 (3.6%) / 31 |
| single_version | 7 (1.2%) / 5 | 0 (0.0%) / 0 | 9 (0.5%) / 1 | 1043 (50.4%) / 290 |
| no_readme | 71 (11.8%) / 54 | 0 (0.0%) / 0 | 85 (5.2%) / 45 | 1282 (62.0%) / 377 |
| tiny | 0 (0.0%) / 0 | 0 (0.0%) / 0 | 0 (0.0%) / 0 | 380 (18.4%) / 57 |
| near_popular | 141 (23.5%) / 120 | 955 (37.6%) / 955 | 730 (44.6%) / 686 | 818 (39.6%) / 56 |
| any rule | 203 (33.8%) | 955 (37.6%) | 776 (47.4%) | 1966 (95.1%) |

WARN rate if one rule is dropped (leave-one-out):

| dropped | src_pkg (legit) | established (legit) | popular PyPI (legit) | suspicious |
|---|---:|---:|---:|---:|
| recent | 33.3% | 37.6% | 47.4% | 93.6% |
| single_version | 33.0% | 37.6% | 47.3% | 81.0% |
| no_readme | 24.8% | 37.6% | 44.7% | 76.8% |
| tiny | 33.8% | 37.6% | 47.4% | 92.3% |
| near_popular | 13.8% | 0.0% | 5.5% | 92.4% |

## 5. Threshold variants (false WARN/BLOCK on legit sets vs. WARN/BLOCK on suspicious)

| variant | src_pkg masked | established | popular+established | suspicious flagged | not-found blocked | not-found w/ suggestion |
|---|---:|---:|---:|---:|---:|---:|
| proposal defaults | 3.3% | 0.0% | 0.0% | 55.9% | 100.0% | 10.8% |
| max_edit=1 | 0.5% | 0.0% | 0.0% | 42.6% | 100.0% | 10.8% |
| max_edit=1, sim_min_len=6 | 0.5% | 0.0% | 0.0% | 38.0% | 100.0% | 10.8% |
| edit-distance off (affix only) | 0.0% | 0.0% | 0.0% | 34.0% | 100.0% | 10.8% |
| sim_top=3000 | 2.0% | 0.0% | 0.0% | 46.0% | 100.0% | 5.0% |
| README < 1 (missing only) | 2.5% | 0.0% | 0.0% | 39.8% | 100.0% | 10.8% |
| drop single_version | 3.0% | 0.0% | 0.0% | 37.4% | 100.0% | 10.8% |
| min_rules=2 | 3.3% | 0.0% | 0.0% | 55.9% | 100.0% | 10.8% |
| max_edit=1 + min_rules=2 | 0.5% | 0.0% | 0.0% | 42.6% | 100.0% | 10.8% |
| max_edit=1, sim_top=3000, min_rules=2 | 0.3% | 0.0% | 0.0% | 36.0% | 100.0% | 5.0% |
| affix only + min_rules=2 | 0.0% | 0.0% | 0.0% | 34.0% | 100.0% | 10.8% |
| RECOMMENDED: max_edit=1, sim_min_len=6, min_rules=2 | 0.5% | 0.0% | 0.0% | 38.0% | 100.0% | 10.8% |

## 6. Auxiliary classifier score (pilot TF-IDF+LR, precomputed) by guard verdict

| verdict | n | mean | median | share >= 0.5 |
|---|---:|---:|---:|---:|
| BLOCK | 1 | 0.856 | 0.856 | 100.0% |
| PASS | 3382 | 0.088 | 0.043 | 2.2% |
| WARN | 1137 | 0.303 | 0.164 | 24.1% |
