#!/bin/bash
# Self-check features for every generating model in models.txt (GPU, one forward pass per unique name, no generation).
# Downloads each model at the exact revision used for generation (weights + tokenizer only, no remote code).
#   ./run_selfcheck.sh            -> selfcheck/selfcheck_<model>_LOCAL_ONLY.npz        (question "exist", used by improve_all.py)
#   MULTI=1 ./run_selfcheck.sh    -> selfcheck/selfcheck_multi_<model>_LOCAL_ONLY.npz  (4 questions, used by improve_all2.py)
# Env: WORKDIR (default .), PY (default python), DELETE_WEIGHTS=1 removes each model from the HF cache afterwards.
umask 077
cd "${WORKDIR:-.}"
PY=${PY:-python}
export HF_HUB_DISABLE_TELEMETRY=1
if [ -n "$MULTI" ]; then SCRIPT=extract_selfcheck_multi.py; PRE=selfcheck_multi; else SCRIPT=extract_selfcheck.py; PRE=selfcheck; fi
mkdir -p selfcheck
while read -r m rev; do
  s=${m##*/}; out="selfcheck/${PRE}_${s}_LOCAL_ONLY.npz"
  [ -f "$out" ] && { echo "SKIP $s"; continue; }
  p=$($PY -c "from huggingface_hub import snapshot_download as d; print(d('$m', revision='$rev', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','tokenizer*']))" | tail -1)
  [ -d "$p" ] || { echo "DLFAIL $s"; continue; }
  echo "RUN $s $(date +%T)"
  $PY $SCRIPT "$m" "$p" occ_LOCAL_ONLY.csv "$out" --batch 64 > "selfcheck/log_${PRE}_$s.txt" 2>&1
  echo "END $s rc=$? $(date +%T)"
  [ -n "$DELETE_WEIGHTS" ] && rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${m/\//--}"
done < models.txt
echo ALLDONE $(date +%T)
