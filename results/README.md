# 실험 결과

모든 파일은 집계값입니다. 답변, 패키지 이름, 라벨 같은 원본 데이터는 [`../data/`](../data/)에 있습니다.
레지스트리 상태는 2026-11-30 PyPI·npm 조회 기준입니다.

## 폴더별 내용

### `1_package_hallucination/`: 로컬 모델이 패키지를 얼마나 지어내는가

| 파일 | 내용 | 만든 코드 |
|---|---|---|
| `tables.md` | 본 실험 전체 표. 6.1 질문 언어 × 과제 유형, 6.2 모델별·크기별 비교, 6.3 지어낸 이름의 반복, 6.4 모델 공개 후 등록된 이름, 범용 Qwen 대조군. 95% 신뢰구간은 과제 단위 bootstrap | `slop/experiment/analyze.py` |
| `results.json` | `tables.md`의 모든 숫자를 기계가 읽을 수 있는 형태로 저장 | 같음 |
| `model_release_dates.json`, `model_release_dates_ctrl.json` | 모델 공개일. "모델 공개 후 등록" 판단 기준 | 직접 작성 |

### `2_install_guard/`: 설치 단계 규칙(slopguard)의 성능

| 파일 | 내용 |
|---|---|
| `main/eval_summary.{md,json}` | 로컬 모델 10개의 추천 이름에 대한 레지스트리·메타데이터·OSV 규칙 평가 |
| `main_ctrl/eval_summary.{md,json}` | 범용 Qwen 대조군 3개를 포함한 13개 모델 기준 |

만든 코드: `slop/guard/eval_guard.py`

### `3_hidden_state_probe/`: 이름을 쓸 때의 hidden state로 학습한 probe

| 파일 | 내용 |
|---|---|
| `train_<model>.json` | 모델별 학습 기록. 고른 층·pooling·규제 강도(`final_cfg`), 층별 검증 AUROC, 탐지기별 교차검증 AUROC, 경고 기준값 |
| `detector_<model>.npz` | 전체 데이터로 학습한 최종 가중치(P1: 토큰 확률만, P2: hidden state만, P12: 둘 다). `slop/probe/flag.py`로 바로 쓸 수 있음. 이름 문자열은 들어 있지 않음 |
| `summary-13-models.json` | 13개 모델의 토큰 확률만 쓴 probe(P1)와 hidden state를 더한 probe(P12) 비교 |

만든 코드: `slop/probe/train_probe.py`

### `4_final_detector/`: 최종 탐지기(hidden-state probe + self-check probe)

| 파일 | 내용 |
|---|---|
| `summary.json` | **13개 모델 평균 최종 결과.** 아래 "키 읽는 법" 참고 |
| `improve_all_<model>.json` | 모델별 원본 결과 |
| `ablation.json` | 구성 요소별 기여. 토큰 확률만(P1), hidden state만(P2), 둘 다(P12), 출력 확률만 쓴 기준선(B1)은 `train_probe.py` 점수로, Yes/No 확률만(SC0), self-check probe(SC), 최종(P12+SC)은 `summary.json`에서 가져옴. 모델별 값 포함 |
| `multi_question/` | self-check 질문을 4가지(존재 여부·인기 여부·용도·설치 방법)로 늘린 실험. 성능 향상 없음 |
| `followup/improve_<model>.json` | 시간 기준 라벨, 학습 데이터 양(learning curve), 반복 신호 실험 |
| `followup/repeat_stats.json` | 이름 종류별(지어낸 이름, 모델 공개 후 등록, 비인기 정상, 인기) 반복 비율 |

만든 코드: `slop/probe/improve_all.py`, `improve_all2.py`, `improve.py`, `repeat_stats.py`, `summarize_all.py`, `ablation.py`

**`summary.json` 키 읽는 법**
- 1단계 키
  - `paper_*`: 기본 라벨(지어낸 이름 vs 모델 공개 전에 등록된 실제 패키지)
  - `time_*`: 모델 공개 후 등록된 이름도 지어낸 이름으로 본 라벨
  - `*_A`: 새 과제 기준 교차검증, `*_B`: 새 이름 기준 교차검증
- 2단계 키(탐지기)
  - `P12`: hidden-state probe
  - `SC`: self-check probe, `SC0`: 학습 없이 Yes/No 확률만 쓴 경우
  - **`P12+SC`: 최종 탐지기**
  - `ALL`, `P12+SC+cons`, `P12+cons+xmodel`: 반복 신호를 더한 경우(최종 방법에서 제외)
- 값
  - `auroc`
  - `tpr_fpr10`, `tpr_fpr5`: 실제 패키지 오탐률 10%, 5% 기준 탐지율
  - `post_release_flag10`, `post_release_flag`: 모델 공개 후 등록된 이름의 경고율(10%, 5% 기준)
  - `established_flag10`, `popular_flag10`: 비인기 정상 패키지, 인기 패키지의 오탐률(10% 기준)

### `5_probe_and_rules/`

| 파일 | 내용 |
|---|---|
| `combo_rules_summary.json` | hidden-state probe(오탐률 5% 기준)와 slopguard 메타데이터 규칙을 단독, OR, AND로 썼을 때의 경고율. 모델 공개 후 등록 1,337건, 공개 전 비인기 패키지 19,359건, 인기 패키지 119,073건 기준 |

만든 코드: `slop/probe/combine_rules.py`

### `figures/`

| 파일 | 내용 |
|---|---|
| `fig1_method_en.png`, `fig1_method_ko.png` | 탐지 방법 개요(원본: `slop/figs/method_en.tex`, `method.tex`) |
| `fig2_attack.png` | 지어낸 이름이 공급망 공격으로 이어지는 경로 |
| `fig3_task_source.png` | 과제 작성 방식·프로그래밍 언어·질문 언어별 결과 |
| `fig4_models.png` | 모델별 지어낸 패키지가 들어있는 답변 비율 |
| `fig5_hidden_state_direction.png`, `fig5_hidden_state_pca.png` | Qwen2.5-Coder-7B 19번째 층 hidden state에서 실제 이름과 지어낸 이름의 분포. 방향 그림은 방향 학습에 쓰지 않은 이름만 표시(원본: `slop/figs/hidden_state_plot.py`) |

## 보고서 숫자와 파일 대응

| 숫자 | 파일 · 위치 |
|---|---|
| 모델별 지어낸 패키지가 들어있는 답변 20.8~48.1% | `1_package_hallucination/tables.md` 6.2 |
| 비교에 쓴 답변 80,000개(로컬 모델 10개 × 질문 1,600개 × 5회) | `tables.md` 맨 앞 "Answers" 줄 |
| 지어낸 고유 이름 23,356개 중 2,368개가 2개 이상 모델에서 반복 | `tables.md` 6.3 |
| 모델 공개 후 등록 이름 393개(표본 1,337건), OSV 악성 2개 | `tables.md` 6.4(로컬 모델 10개 기준 346개, OSV 악성 2개), 대조군 절 마지막 요약 표(13개 모델 기준 393개, 1,337건) |
| 토큰 확률만 AUROC 0.843 → hidden state 추가 0.942(새 이름) | `3_hidden_state_probe/summary-13-models.json` |
| 최종 탐지기 AUROC 0.960 / 0.952 | `summary.json` → `paper_A` / `paper_B` → `P12+SC` → `auroc` |
| 탐지율(오탐률 10%) 87.6% / 84.7%, (5%) 76.2% / 73.1% | 같은 위치 `tpr_fpr10`, `tpr_fpr5` |
| 모델 공개 후 등록 이름 경고율 75.5%(5% 기준 61.0%) | `paper_B` → `P12+SC` → `post_release_flag10`, `post_release_flag` |
| 인기 패키지 오탐 7.1%(경고 없이 통과 93%), 비인기 정상 패키지 오탐 39.6% | `paper_B` → `P12+SC` → `popular_flag10`, `established_flag10` |
| Ablation: 토큰 확률만 52.7%, Yes/No 확률만 62.0%, + hidden state 82.8% / 81.0%, 최종 84.7% | `4_final_detector/ablation.json` → `train_probe_nested.P1`, `improve_all_fixed` |
| Hidden state 그림: 학습에 안 쓴 이름 AUROC 0.933, PCA 첫 주성분 AUROC 0.79 | `slop/figs/hidden_state_plot.py` 실행 출력 |
| 메타데이터 규칙과 오탐 수준을 맞춘 비교: 39% vs 61% | `5_probe_and_rules/combo_rules_summary.json`(규칙), `summary.json`의 `post_release_flag`(탐지기) |
| 반복 신호를 더하면 88.5% / 78.4% | `paper_B` → `ALL` |
| 시간 기준 라벨 AUROC 0.945, 탐지율 81.8% | `time_B` → `P12+SC` |
| 학습 이름 25·50·100% → 65.3·68.5·70.6% | `followup/improve_<model>.json` → `learning_curve_P12` |
