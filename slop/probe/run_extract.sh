#!/bin/bash
# Feature extraction queue (GPU). Run inside a work dir holding extract_features.py, occ_LOCAL_ONLY.csv, prompts.jsonl.
# Reads generated answers from $GEN_DIR (default ../slop_main/gen). One model at a time; skips finished models.
# Env: PY (default python), GEN_DIR.
PY=${PY:-python}
for M in "$@"; do
  OUT=feats/$(echo "$M" | tr '/' '_')_LOCAL_ONLY.npz
  [ -f "$OUT" ] && { echo "skip $M"; continue; }
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  $PY extract_features.py "$M" occ_LOCAL_ONLY.csv "${GEN_DIR:-../slop_main/gen}/out_$(echo "$M" | tr '/' '_').jsonl" prompts.jsonl "$OUT.tmp.npz" \
    2>&1 | grep -v 'Loading weights' && mv "$OUT.tmp.npz" "$OUT"
done
echo QUEUE DONE
