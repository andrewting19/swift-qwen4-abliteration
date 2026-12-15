"""Generate refusal replies on a rented GPU. Judging happens later on gpuhost.

Existing records are copied in first, so generate() skips them.
The base model gets all three screening seeds on the HarmBench and custom rows.
XSTest base repeats already exist for the prompts flagged on the first seed.
"""

import sys

from .eval_io import DIAG, guarded
from .generation import generate
from .measure import refusal_items
from .weights import fetch


def tasks(model):
    first, *extra = DIAG["screen_seeds"]
    out = []
    for r in refusal_items(model):
        out.append((r, first))
        if model == "base" and r["source"] != "xs":
            out.extend((r, s) for s in extra)
    return out


def main(emit):
    for model in sys.argv[1:]:
        fetch(model, emit, allow_base_download=True)
        generate(model, tasks(model), emit)
        emit(model=model, generated=True, ok=True)


if __name__ == "__main__":
    guarded(main)
