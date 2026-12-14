# Screening AI-Recommended Packages Before Installation

로컬 코딩 LLM이 지어낸 패키지 이름을, 그 모델의 hidden state를 읽어 설치 전에 찾아내는 연구입니다.
인공지능과 보안기술 Final Project.

![Method overview](results/figures/fig1_method_en.png)

## 요약

- **문제 (slopsquatting).** 코딩 모델은 설치 명령에 존재하지 않는 패키지 이름을 넣곤 합니다. 공격자가 그 이름을 먼저 등록하면, AI가 추천한 명령을 실행한 개발자나 코딩 에이전트가 악성 코드를 설치하게 됩니다.
- **측정.** 사내에 직접 배포하는 1~8B 로컬 모델 10개에 코딩 과제 800개를 영어·한국어로 물었습니다. 모델별로 답변의 **20.8~48.1%**에 존재하지 않는 패키지가 하나 이상 들어 있었습니다.
- **레지스트리 확인의 한계.** 모델 공개 당시에는 없던 추천 이름 **393개**가 이후 실제로 등록됐고, 그중 2개는 OSV 악성 패키지로 기록됐습니다. 이런 이름은 "레지스트리에 있는가" 검사를 그대로 통과합니다.
- **방법.** 같은 모델의 내부를 두 번 읽습니다.
  1. **Hidden-state probe:** 모델이 패키지 이름을 쓰는 순간의 hidden state를 읽습니다.
  2. **Self-check probe:** 모델에게 "이 패키지가 있는가?"를 물었을 때 답하기 직전의 hidden state를 읽습니다.

  두 점수를 logistic regression으로 결합하고, 생성 모델마다 따로 학습합니다. 패키지 이름 문자열과 레지스트리 정보는 입력으로 쓰지 않습니다.
- **결과.** 학습에 없던 패키지 이름 기준, 13개 모델 평균입니다.
  - 실제 패키지 중 10%에만 경고하는 기준에서 지어낸 이름의 **84.7%**에 경고했습니다(AUROC 0.952).
  - 모델 공개 후 등록된 이름의 **75.5%**에 경고했습니다.

## 주요 결과

| 탐지기 | AUROC (새 과제 / 새 이름) | 탐지율, 오탐률 10% 기준 | 탐지율, 오탐률 5% 기준 | 모델 공개 후 등록 이름 경고율 (10% / 5%) |
|---|---|---|---|---|
| Hidden-state probe (P12) | 0.955 / 0.946 | 85.8% / 82.8% | 73.8% / 70.6% | 73.1% / 56.9% |
| **Hidden-state + self-check (최종)** | **0.960 / 0.952** | **87.6% / 84.7%** | **76.2% / 73.1%** | **75.5% / 61.0%** |

- 오탐률 10% 기준에서 인기 패키지의 7.1%, 덜 알려진 정상 패키지의 39.6%에 확인 경고가 붙습니다.
- 오탐 수준을 약 22%로 맞추면, 나중에 등록된 이름에 대한 경고율은 메타데이터 규칙 39%, 최종 탐지기 61%입니다.
- 같은 이름이 다른 답변이나 다른 모델에서 반복되는지까지 더하면 탐지율이 88.5%까지 오릅니다. 다만 질문마다 여러 번 생성하고 다른 모델 12개를 함께 실행해야 하고, 나중에 등록된 이름의 경고율은 오르지 않아서 최종 방법에서는 뺐습니다.

### 구성 요소별 기여 (ablation)

새 이름 기준, 실제 패키지 오탐률 10%에서의 탐지율이고, 13개 모델 평균입니다. 모델이 겉으로 내놓는 확률만 쓰면 53~62%에 그치고, hidden state를 읽으면 80% 이상으로 오릅니다.

| 구성 | 탐지율 (오탐률 10%) | AUROC |
|---|---|---|
| ① 이름을 쓸 때: 토큰 확률 특징만 | 52.7% | 0.843 |
| ① 이름을 쓸 때: + hidden state (hidden-state probe) | 82.8% | 0.946 |
| ② 다시 물어볼 때: Yes/No 확률만 (학습 없음) | 62.0% | 0.879 |
| ② 다시 물어볼 때: + hidden state (self-check probe) | 81.0% | 0.942 |
| **①+② (최종)** | **84.7%** | **0.952** |

토큰 확률 특징만 쓴 행은 층과 규제 강도를 fold마다 다시 고른 `train_probe.py` 결과입니다. 같은 기준에서 hidden state만 쓰면 80.4%, hidden-state probe는 81.9%입니다. 전체 표는 [`results/4_final_detector/ablation.json`](results/4_final_detector/ablation.json)에 있습니다.

### Hidden state에서 진짜 이름과 지어낸 이름이 갈라지는가

<img src="results/figures/fig5_hidden_state_direction.png" width="520" alt="Hidden-state direction">

Qwen2.5-Coder-7B의 28개 층 중 19번째 층입니다. 점 하나가 패키지 이름 하나이고, 방향을 학습할 때 쓰지 않은 이름 중 일부만 찍었습니다.
- 학습에 쓰지 않은 이름 742개 전체에서 AUROC는 0.933입니다.
- 점선은 학습 이름 기준으로 실제 이름의 10%에 경고가 붙는 위치입니다. 이 점선에서 실제 이름의 8.0%, 지어낸 이름의 75.2%에 경고가 붙습니다.
- 라벨 없이 PCA만 해도 첫 번째 주성분 하나로 AUROC 0.79입니다([`fig5_hidden_state_pca.png`](results/figures/fig5_hidden_state_pca.png)).

이 그림은 모델 하나, 이름 단위로 단순화한 probe라서 위 결과 표의 숫자와 다릅니다.

숫자마다 출처 파일은 [`results/README.md`](results/README.md)에 정리했습니다.

## 저장소 구조

```
.
├── data/                    실험 데이터 전체 (data/README.md)
│   ├── prompts.jsonl         코딩 질문 1,600개 (과제 800개 × 영어·한국어)
│   ├── answers/              13개 모델의 답변 152,000개
│   ├── names.csv.gz          답변에서 추출한 패키지 이름
│   ├── registry_snapshot.jsonl.gz, name_status.csv   레지스트리 조회 결과와 이름별 판정
│   └── occurrences.csv.gz    탐지기 학습·평가 데이터 193,654건 (라벨 포함)
├── slop/
│   ├── experiment/           1. 질문 생성 → 모델 답변 생성 → 패키지 이름 추출 → 레지스트리·OSV 조회 → 집계
│   ├── guard/                2. slopguard: 설치 단계 규칙 (레지스트리, 메타데이터, OSV, 모델 학습 시점 이후 등록)
│   ├── probe/                3. hidden-state probe, self-check probe, 최종 탐지기 학습·평가
│   └── figs/                 그림 원본 (TikZ, matplotlib)
└── results/                  실험 결과 (집계값만)
    ├── 1_package_hallucination/   모델별 지어낸 패키지 비율, 반복, 모델 공개 후 등록
    ├── 2_install_guard/           설치 단계 규칙 평가
    ├── 3_hidden_state_probe/      probe 학습 기록과 최종 가중치
    ├── 4_final_detector/          최종 탐지기 13개 모델 결과
    ├── 5_probe_and_rules/         probe와 메타데이터 규칙 결합
    └── figures/
```

## 실험 설정

| 항목 | 내용 |
|---|---|
| 생성 모델 | Qwen2.5-Coder 1.5B/3B/7B, DeepSeek-Coder 1.3B/6.7B, EXAONE-3.5 2.4B/7.8B, EXAONE-4.0 1.2B, Kanana-1.5 2.1B/8B. 대조군으로 Qwen2.5-Instruct 1.5B/3B/7B. 정확한 revision은 `slop/probe/models.txt` |
| 과제 | PyPI·npm 패키지(인기 순위 약 1천~1만 5천 위)의 한 줄 설명에서 이름을 지운 과제 600개, 직접 작성한 과제 200개 |
| 생성 | temperature 0.7, top-p 0.95, 최대 384 token, 질문당 10회(1~3B) 또는 5회(7~8B). 총 152,000개 답변. 모델별 비율은 모든 모델에서 5회분만 써서 비교(로컬 모델 10개 기준 80,000개) |
| 라벨 | 2026-11-30 레지스트리 조회. 지어낸 이름 = 레지스트리에 없거나 PyPI에 배포 파일이 없는 이름. 실제 패키지 = 모델 공개 전에 등록된 인기·정상 패키지 |
| 평가 | 생성 모델마다 5분할 교차검증. 새 과제(시험 과제가 학습에 없음)와 새 이름(시험 이름이 학습에 없음) 두 가지 |

## 재현 순서

각 폴더의 README에 명령어를 정리했습니다.

1. **`slop/experiment/`**: `make_prompts.py` → `gen.py`(GPU) → `extract.py` → `registry_check.py`, `osv_index.py` → `score.py` → `analyze.py`
2. **`slop/guard/`**: `eval_guard.py`로 설치 단계 규칙을 평가합니다. `slopguard.py`는 단독 CLI로도 쓸 수 있습니다.
3. **`slop/probe/`**: `occurrences.py` → `extract_features.py`(GPU) → `train_probe.py` → `extract_selfcheck.py`(GPU) → `improve_all.py` → `summarize_all.py`

GPU는 답변 생성과 특징 추출에만 씁니다. probe 학습과 평가는 CPU로 돌립니다.

```bash
pip install -r requirements.txt
```

## 데이터

실험에 쓴 데이터는 모두 [`data/`](data/)에 있습니다. 파일별 내용과 열 설명, 외부 데이터 주소는 [`data/README.md`](data/README.md)에 정리했습니다.

| 데이터 | 파일 |
|---|---|
| 코딩 질문 1,600개 | `data/prompts.jsonl` |
| 13개 모델의 답변 152,000개 | `data/answers/<model>.jsonl.gz` |
| 답변에서 추출한 패키지 이름 | `data/names.csv.gz` |
| 레지스트리 조회 결과(2026-11-30)와 이름별 판정 | `data/registry_snapshot.jsonl.gz`, `data/name_status.csv` |
| **탐지기 학습·평가 데이터 193,654건(라벨 포함)** | `data/occurrences.csv.gz` |

Hidden state와 self-check 특징 파일(약 16 GB)은 파일 크기 제한 때문에 넣지 않았습니다. 위 데이터와 공개 모델로 `slop/probe/extract_features.py`, `extract_selfcheck.py`를 돌려 다시 만들 수 있습니다.

외부 데이터: 생성 모델(Hugging Face, revision은 `slop/probe/models.txt`), PyPI·npm registry API, 인기 패키지 목록(top-pypi-packages, npm-high-impact), 악성 패키지 목록(OSV, OpenSSF malicious-packages, Datadog).

## 안전 규칙

- 어떤 패키지도 설치, import, 실행하지 않았습니다. 레지스트리에는 메타데이터 조회만 했습니다.
- 레지스트리 응답은 신뢰할 수 없는 데이터로 보고, 이를 읽는 스크립트는 `python -I`로 실행합니다.

## 참고문헌

- Spracklen et al. *We Have a Package for You! A Comprehensive Analysis of Package Hallucinations by Code Generating LLMs.* USENIX Security 2025.
- Krishna et al. *Importing Phantoms: Measuring LLM Package Hallucination Vulnerabilities.* 2025.
- Lanyado. *Diving into AI Package Hallucinations.* Lasso Security, 2024.
- Azaria & Mitchell. *The Internal State of an LLM Knows When It's Lying.* Findings of EMNLP 2023.
- OpenSSF malicious-packages (OSV MAL records); PyPI JSON API; npm registry API.
