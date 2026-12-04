#!/bin/bash
# improve_all.py for all 13 models (DUMP=--dump also saves out-of-fold scores, LOCAL_ONLY) (CPU), 3 models at a time x 5 fold workers, 1 BLAS thread each.
cd "${WORKDIR:-.}"   # work dir: scripts, occ_LOCAL_ONLY.csv, feats/, out/, selfcheck/, popular/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=${OUT:-out_all}; mkdir -p $OUT
cut -d' ' -f1 models.txt |
xargs -P 3 -I{} bash -c 'm="{}"; s="${m##*/}"; f="feats/${m//\//_}_LOCAL_ONLY.npz";
  echo "START $s $(date +%T)"; $0 improve_all.py "$m" occ_LOCAL_ONLY.csv "$f" "out/train_$s.json" "selfcheck/selfcheck_${s}_LOCAL_ONLY.npz" ${POPULAR:-popular} '"$OUT"' --jobs 5 $DUMP > "'"$OUT"'/log_$s.txt" 2>&1;
  echo "END $s rc=$? $(date +%T)"' $PY
echo ALLDONE $(date +%T)
