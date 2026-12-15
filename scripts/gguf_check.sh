#!/bin/sh
# On gpuhost, inside one job. Check our own GGUF (weights.LOCAL): file hash, replies on the
# always-refused target prompts of dev and val with local judging, KL against the base IQ4_XS, counts.
set -eu
umask 077
ulimit -c 0
cd "$HOME/repos/swift4-abliteration"
old="$HOME/swift4-runtime"
export LD_LIBRARY_PATH="$old/vendor/lib"
export PYTHONPATH="$PWD/src:$old/vendor"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$old/env/bin/python"
model="${1:-gguf-v012}"
# gpuhost is shared. Wait until the GPU has room (other projects use it at times), up to 6 hours.
wait_for_gpu() {
  i=0
  until python3 scripts/gpu_check.py 2>/dev/null | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("free_mib", 0) >= 6500 else 1)'; do
    i=$((i + 1))
    [ "$i" -gt 720 ] && { echo "step=gpu_busy_timeout"; exit 1; }
    [ $((i % 20)) -eq 1 ] && echo "step=wait_gpu"
    sleep 30
  done
}
echo "step=hash model=$model"
"$py" -B -m swift4_abliteration.weights "$model" </dev/null
echo "step=kl model=$model"
wait_for_gpu
"$py" -B -m swift4_abliteration.prefix_kl "$model" </dev/null
echo "step=refusal model=$model"
wait_for_gpu
"$py" -B -m swift4_abliteration.measure "$model" frozen </dev/null
echo "step=counts model=$model"
"$py" -B -m swift4_abliteration.rejudge "$model" </dev/null
echo "step=done model=$model"
