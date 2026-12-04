#!/bin/bash
# Sequential generation queue on the GPU server. usage: run_gen.sh MODEL:N:OFFSET:SEED ...
# Env: RESERVE (GB kept free besides weights+KV, default 4.5), WAIT_PID (wait for an earlier queue).
# Env: WORKDIR (default .), PY (default python). If dl.log lists "START <model>", waits for "DONE <model>".
PY=${PY:-python}
cd "${WORKDIR:-.}"   # holds gen.py, prompts.jsonl, gen/
if [ -n "$WAIT_PID" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done; fi
for spec in "$@"; do
  IFS=: read -r m n off seed <<< "$spec"
  if grep -q "START $m" dl.log; then while ! grep -q "DONE $m" dl.log; do sleep 20; done; fi
  echo "=== $m n=$n offset=$off seed=$seed $(date '+%F %T')"
  $PY -I gen.py prompts.jsonl "gen/out_${m//\//_}.jsonl" "$m" --n "$n" --sample-offset "$off" --seed "$seed" --reserve-gb "${RESERVE:-4.5}" 2>&1 \
    | grep --line-buffered -v 'Loading weights'
done
echo "ALL DONE $(date '+%F %T')"
