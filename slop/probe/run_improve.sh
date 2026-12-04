#!/bin/bash
# CPU-only follow-up runs (improve.py) for all 13 models, 3 models at a time x 5 fold workers, 1 BLAS thread each.
cd "${WORKDIR:-.}"   # work dir: scripts, occ_LOCAL_ONLY.csv, feats/, out/, selfcheck/, popular/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
mkdir -p ${OUT:-out_improve}
printf '%s\n' Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct \
  Qwen/Qwen2.5-7B-Instruct kakaocorp/kanana-1.5-8b-instruct-2505 deepseek-ai/deepseek-coder-6.7b-instruct \
  LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct kakaocorp/kanana-1.5-2.1b-instruct-2505 Qwen/Qwen2.5-Coder-1.5B-Instruct \
  Qwen/Qwen2.5-Coder-3B-Instruct LGAI-EXAONE/EXAONE-4.0-1.2B deepseek-ai/deepseek-coder-1.3b-instruct \
  LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct |
xargs -P 3 -I{} bash -c 'm="{}"; s="${m##*/}"; f="feats/${m//\//_}_LOCAL_ONLY.npz";
  echo "START $s $(date +%T)"; $0 improve.py "$m" occ_LOCAL_ONLY.csv "$f" "out/train_$s.json" ${OUT:-out_improve} --jobs 5 > "${OUT:-out_improve}/log_$s.txt" 2>&1;
  echo "END $s rc=$? $(date +%T)"' $PY
echo ALLDONE $(date +%T)
