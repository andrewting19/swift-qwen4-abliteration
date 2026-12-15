#!/bin/sh
# On gpuhost, inside one job. Judge existing replies with the local judge and write aggregate reports.
# No generation happens if all records exist.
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
  "$py" -B -m swift4_abliteration.measure "$model" refusal </dev/null
  "$py" -B scripts/finish_refusal.py "$model" </dev/null
done
