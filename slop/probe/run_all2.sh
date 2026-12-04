#!/bin/bash
# improve_all2.py for all 13 models (CPU), 3 models at a time x 5 fold workers, 1 BLAS thread each.
cd "${WORKDIR:-.}"   # work dir: scripts, occ_LOCAL_ONLY.csv, feats/, out/, selfcheck/, popular/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=${OUT:-out_all2}; mkdir -p $OUT
cut -d' ' -f1 models.txt |
xargs -P 4 -I{} bash -c 'm="{}"; s="${m##*/}"; f="feats/${m//\//_}_LOCAL_ONLY.npz";
  echo "START $s $(date +%T)"; $0 improve_all2.py "$m" occ_LOCAL_ONLY.csv "$f" "out/train_$s.json" "selfcheck/selfcheck_multi_${s}_LOCAL_ONLY.npz" ${POPULAR:-popular} '"$OUT"' --jobs 5 > "'"$OUT"'/log_$s.txt" 2>&1;
  echo "END $s rc=$? $(date +%T)"' $PY
echo ALLDONE $(date +%T)
