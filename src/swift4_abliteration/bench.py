"""Throughput check with public capability prompts only. Prints counts and speeds."""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time

from .bel import SLOTS, infer, server
from .capabilities import samples
from .eval_io import guarded


def main(emit):
    model = sys.argv[1] if len(sys.argv) > 1 else "base"
    cap = int(os.environ.get("BENCH_CAP", "1536"))
    n = int(os.environ.get("BENCH_N", str(2 * SLOTS)))
    items = [r for r in samples() if r["suite"] in ("mmlu", "ifeval", "lcb")][:n]
    with server(model, emit) as path, ThreadPoolExecutor(SLOTS) as pool:
        start = time.monotonic()
        jobs = [pool.submit(infer, path, r["q"], 1000 + i, cap) for i, r in enumerate(items)]
        done = [j.result() for j in jobs]
        elapsed = time.monotonic() - start
    tokens = sum(r["n_out"] for r in done)
    emit(
        model=model,
        slots=SLOTS,
        backend_sampling=os.environ.get("SWIFT4_BACKEND_SAMPLING") == "1",
        batch=os.environ.get("SWIFT4_BATCH", "512"),
        ubatch=os.environ.get("SWIFT4_UBATCH", "256"),
        lora=bool(os.environ.get("SWIFT4_LORA")),
        requests=len(done),
        tokens=tokens,
        seconds=round(elapsed, 1),
        tps=round(tokens / elapsed, 1),
        complete=sum(r["complete"] for r in done),
        truncated=sum(r["truncated"] for r in done),
    )


if __name__ == "__main__":
    guarded(main)
