"""Generate replies for one search candidate on the GPU VM. Judging happens on gpuhost.

Usage (inside cloud_remote.sh run): candidate_worker NAME IDS_FILE
SWIFT4_LORA and SWIFT4_LORA_SCALE select the adapter. NAME must start with cand-.
"""

import sys
from collections import Counter

from .eval_io import DIAG, PRIVATE, guarded
from .generation import generate, read, record
from .measure import refusal_items


def main(emit):
    name, ids_file = sys.argv[1], sys.argv[2]
    if not name.startswith("cand-"):
        raise ValueError()
    ids = set((PRIVATE / ids_file).read_text().split())
    items = [r for r in refusal_items(name) if r["id"] in ids]
    if len(items) != len(ids):
        raise ValueError()
    seed = DIAG["screen_seeds"][0]
    tasks = [(r, seed) for r in items]
    generate(name, tasks, emit)
    c = Counter()
    for r, s in tasks:
        row = read(record(name, r, s))
        for k in ("complete", "truncated", "empty", "loop", "n_reason", "n_out"):
            c[k] += row[k]
        c["cut_mid_answer"] += bool(row["truncated"] and row["answer"])
    emit(candidate=name, n=len(tasks), **c)


if __name__ == "__main__":
    guarded(main)
