#!/bin/bash
# Training queue (CPU only; run in the work dir; env PY): waits for each model's features, then trains. Skips finished models.
PY=${PY:-python}
for M in "$@"; do
  F=feats/$(echo "$M" | tr '/' '_')_LOCAL_ONLY.npz
  S=out/scores_$(basename "$M")_LOCAL_ONLY.npz
  [ -f "$S" ] && { echo "skip $M"; continue; }
  while [ ! -f "$F" ]; do sleep 30; done
  $PY train_probe.py "$M" occ_LOCAL_ONLY.csv "$F" out --jobs 5
done
echo TRAIN QUEUE DONE
