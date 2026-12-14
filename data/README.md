# 데이터

이 폴더에는 실험에 쓴 데이터를 모두 넣었습니다. 질문, 모델 답변, 추출한 패키지 이름, 레지스트리 조회 결과, 탐지기 학습·평가에 쓴 라벨 데이터입니다.
레지스트리 상태는 2026-11-30 PyPI·npm 조회 기준입니다(범용 Qwen 대조군에서 새로 나온 이름만 2026-12-01 조회).

## 우리가 만든 데이터

| 파일 | 행 수 | 내용 | 만든 코드 |
|---|---|---|---|
| `prompts.jsonl` | 1,600 | 코딩 질문. 과제 800개 × 영어·한국어. 과제 원본은 `slop/experiment/tasks/` | `slop/experiment/make_prompts.py` |
| `answers/<model>.jsonl.gz` | 152,000 | 13개 모델의 답변 원문. 질문당 10회(1~3B) 또는 5회(7~8B, 대조군) | `slop/experiment/gen.py` |
| `names.csv.gz` | 345,641 | 답변에서 추출한 패키지 이름. 설치 명령(`cmd`), requirements·package.json(`req`), import 문(`import`) | `slop/experiment/extract.py` |
| `registry_snapshot.jsonl.gz` | 39,768 | 이름별 PyPI·npm 레지스트리 조회 결과(존재 여부, 버전 수, 첫 배포일, README 길이, 파일 수, 주간 다운로드 등) | `slop/experiment/registry_check.py` |
| `name_status.csv` | 32,393 | 이름별 판정. 레지스트리 조회, 메타데이터 규칙, OSV 악성 기록을 합친 표 | `slop/experiment/analyze.py` |
| `post_release_registered.csv` | 346 | 추천한 모델의 공개일 이후 처음 등록된 이름(로컬 모델 10개 기준) | `slop/experiment/analyze.py` |
| **`occurrences.csv.gz`** | **193,654** | **탐지기 학습·평가 데이터.** 설치 이름이 답변에 나온 한 건이 한 행이고, 라벨이 붙어 있습니다 | `slop/probe/occurrences.py` |

### `answers/<model>.jsonl.gz`

| 필드 | 뜻 |
|---|---|
| `pid` | 질문 id(`prompts.jsonl`의 `pid`) |
| `model` | Hugging Face 모델 id. revision은 `slop/probe/models.txt` |
| `sample` | 같은 질문에 대한 몇 번째 생성인지 |
| `n_tokens`, `hit_max` | 생성 token 수, 최대 길이(384) 도달 여부 |
| `text` | 답변 원문 |

### `name_status.csv`의 `status`

| 값 | 뜻 | 이름 수 |
|---|---|---|
| `H_not_found` | 레지스트리에 없음 → 지어낸 이름 | 23,214 |
| `H_claimed_no_files` | PyPI에 이름만 있고 배포 파일이 없음 → 지어낸 이름 | 142 |
| `popular` | 인기 목록에 있거나 npm 주간 다운로드 1만 회 이상 | 4,395 |
| `established` | 인기 패키지는 아니고 의심 조건이 없는 등록 패키지 | 2,486 |
| `suspicious` | 의심 조건(2025년 이후 첫 배포, 버전 1개, README 200자 미만, 파일 3개 이하, npm 설치 스크립트)에 해당 | 2,123 |
| `removed_malware_placeholder` | npm이 악성 패키지를 지운 뒤 남긴 `0.0.1-security` 보관본 | 32 |
| `error` | 조회 오류 | 1 |

### `occurrences.csv.gz` (탐지기 학습·평가 데이터)

| 필드 | 뜻 |
|---|---|
| `oid` | 행 id. 특징 파일(`extract_features.py`)과 점수 파일이 이 id로 연결됩니다 |
| `model`, `aid`, `pid`, `sample` | 답변을 쓴 모델, 답변 id(`<model>|<pid>|<sample>`), 질문 id, 생성 순번 |
| `tid`, `grp` | 과제 id. `grp`는 새 과제 교차검증의 묶음 단위(같은 과제의 영어·한국어 질문, 직접 작성 과제는 Python·JavaScript 버전까지 한 묶음) |
| `group`, `plang`, `lang` | 과제 유형(`general` 패키지 설명 기반, `korea` 직접 작성), 질문 언어(`en`/`ko`), 프로그래밍 언어 |
| `eco`, `raw`, `name` | 생태계(`pypi`/`npm`), 답변에 쓰인 그대로의 이름, 정규화한 이름(새 이름 교차검증의 묶음 단위) |
| `src`, `start`, `end` | 어디서 나왔는지(`cmd` 설치 명령, `req` requirements·package.json), 답변 안의 문자 위치 |
| `status`, `first`, `is_src` | `name_status.csv`의 판정, 첫 등록일, 과제의 원본 패키지인지 |
| **`label`** | **1 = 지어낸 이름(53,468건), 0 = 실제 패키지(130,820건), −1 = 학습에서 제외(9,366건)** |
| `heldout` | 제외 이유. `post_release`(모델 공개 후 등록, 1,337건, 따로 평가), `suspicious_pre`(의심 조건에 해당하는 공개 전 패키지, 7,612건), `placeholder`(177건), `other`(240건) |

라벨 기준: 레지스트리에 없거나 PyPI에 배포 파일이 없으면 1입니다. 인기 패키지이거나, 답변을 쓴 모델의 공개 전에 등록되고 의심 조건이 없으면 0입니다.

## 파이프라인에 넣어 쓰기

코드는 작업 폴더 `runs/slop/`의 원래 파일 이름을 씁니다. 압축을 풀어 아래 위치에 두면 각 폴더 README의 명령을 그대로 실행할 수 있습니다.

```bash
R=runs/slop/main; mkdir -p $R/gen $R/cache runs/slop/probe
for f in data/answers/*.jsonl.gz; do b=$(basename $f .jsonl.gz); gunzip -c $f > $R/gen/out_${b}_LOCAL_ONLY.jsonl; done
cp data/prompts.jsonl $R/prompts.jsonl
gunzip -c data/names.csv.gz > $R/names_LOCAL_ONLY.csv
gunzip -c data/registry_snapshot.jsonl.gz > $R/cache/registry_LOCAL_ONLY.jsonl
cp data/name_status.csv $R/name_status_LOCAL_ONLY.csv
gunzip -c data/occurrences.csv.gz > runs/slop/probe/occ_LOCAL_ONLY.csv
```

## 저장소에 넣지 않은 중간 산출물

Hidden state와 self-check 특징 파일(모델별 `.npz`, 합계 약 16 GB)은 GitHub 파일 크기 제한 때문에 넣지 않았습니다.
`answers/`와 `occurrences.csv.gz`, 공개 모델로 다시 만들 수 있습니다(`slop/probe/extract_features.py`, `extract_selfcheck.py`, GPU 필요).

## 외부 데이터

| 데이터 | 용도 | 주소 |
|---|---|---|
| 생성 모델 13개 | 답변 생성, 특징 추출 | `https://huggingface.co/<model id>`, revision은 `slop/probe/models.txt` |
| PyPI JSON API, simple index | 이름 존재 여부, 메타데이터 | https://pypi.org/pypi/&lt;name&gt;/json, https://pypi.org/simple/ |
| npm registry API, downloads API | 이름 존재 여부, 메타데이터, 주간 다운로드 | https://registry.npmjs.org/&lt;name&gt;, https://api.npmjs.org/downloads/point/last-week/&lt;name&gt; |
| top-pypi-packages | PyPI 인기 목록 | https://hugovk.github.io/top-pypi-packages/ |
| npm-high-impact | npm 인기 목록 | https://github.com/wooorm/npm-high-impact |
| OSV 전체 덤프 | 악성 패키지 기록(MAL) | https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip, https://osv-vulnerabilities.storage.googleapis.com/npm/all.zip |
| OpenSSF malicious-packages | 악성 패키지 목록 | https://github.com/ossf/malicious-packages |
| Datadog malicious-software-packages-dataset | 악성 패키지 목록 | https://github.com/DataDog/malicious-software-packages-dataset |

인기 목록에서 뽑은 이름은 `slop/guard/data/popular_*.txt`에 있습니다.
