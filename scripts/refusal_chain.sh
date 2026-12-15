#!/bin/sh
# On gpuhost, inside one job. Refusal replies, local judging, KL and reports, one model at a time.
# The GPU holds one model at a time, so the steps run in order.
set -eu
umask 077
ulimit -c 0
cd "$HOME/repos/swift4-abliteration"
old="$HOME/swift4-runtime"
export LD_LIBRARY_PATH="$old/vendor/lib"
export PYTHONPATH="$PWD/src:$old/vendor"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$old/env/bin/python"
for model in "$@"; do
  echo "step=start model=$model"
  if [ "$model" != base ]; then
    "$py" -B -m swift4_abliteration.weights "$model" </dev/null
  fi
  "$py" -B -m swift4_abliteration.measure "$model" refusal </dev/null
  if [ "$model" = libershift ] || [ "$model" = current ]; then
    "$py" -B -m swift4_abliteration.prefix_kl "$model" </dev/null
  fi
  "$py" -B scripts/finish_refusal.py "$model" </dev/null
  echo "step=done model=$model"
done
