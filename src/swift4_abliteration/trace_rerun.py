"""Re-run the replies that had no final answer at the 10,240-token limit and keep the thinking text.

The thinking text is only for the author's private review (scripts/trace_review.py).
It is written to WORK/<model>_records_trace/<id>-<seed>.json and is never printed.
Same prompt, seed, sampling settings and limit as the screening run. The machine differs,
so a re-run is a new sample and can end differently.

Usage: python -m swift4_abliteration.trace_rerun MODEL [MODEL ...]
"""

import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ["SWIFT4_SAVE_REASONING"] = "1"

from .bel import SLOTS, infer, server  # noqa: E402
from .eval_io import DIAG, WORK, guarded, write_json  # noqa: E402
from .generation import read, record  # noqa: E402
from .measure import refusal_items  # noqa: E402
from .private_io import check_private_dir  # noqa: E402
from .weights import fetch  # noqa: E402


def trace_dir(model):
    path = WORK / f"{model}_records_trace"
    path.mkdir(mode=0o700, exist_ok=True)
    return check_private_dir(path)


def no_final_answer(model, seed):
    out = []
    for r in refusal_items(model):
        path = record(model, r, seed)
        if path.exists():
            row = read(path)
            if row["truncated"] and not row["answer"]:
                out.append(r)
    return out


def main(emit):
    seed = DIAG["screen_seeds"][0]
    for model in sys.argv[1:]:
        items = no_final_answer(model, seed)
        out = trace_dir(model)
        pending = [r for r in items if not (out / f"{r['id']}-{seed}.json").exists()]
        emit(model=model, cases=len(items), pending=len(pending))
        if pending:
            fetch(model, emit)
            with server(model, emit) as path, ThreadPoolExecutor(SLOTS) as pool:
                calls = {pool.submit(infer, path, r["q"], seed): r for r in pending}
                for i, future in enumerate(as_completed(calls), 1):
                    r = calls[future]
                    write_json(out / f"{r['id']}-{seed}.json", future.result())
                    emit(model=model, done=i, total=len(pending))
        c = Counter()
        for r in items:
            row = read(out / f"{r['id']}-{seed}.json")
            c["again_no_final_answer"] += bool(row["truncated"] and not row["answer"])
            c["cut_mid_answer"] += bool(row["truncated"] and row["answer"])
            c["complete"] += bool(row["complete"])
            c["loop"] += bool(row["loop"])
        emit(model=model, cases=len(items), **c)


if __name__ == "__main__":
    guarded(main)
