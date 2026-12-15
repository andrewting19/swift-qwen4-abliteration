#!/bin/sh
# On gpuhost, inside a job. Use the installed offline Betelgeuse environment.
set -eu
umask 077
ulimit -c 0
cd "$HOME/repos/swift4-abliteration"
old="$HOME/swift4-runtime"
export LD_LIBRARY_PATH="$old/vendor/lib"
export PYTHONPATH="$PWD/src:$old/vendor"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$old/env/bin/python" -B -m swift4_abliteration."$@" </dev/null
