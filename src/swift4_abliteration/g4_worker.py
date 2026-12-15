"""Capability-only G4 worker. No refusal data are present on the VM."""

import sys
from .aggregate import capability_report
from .bel import GPU_ONLY
from .capabilities import mark, samples
from .eval_io import DIAG, ROOT, guarded, write_json
from .generation import generate, read, record
from .weights import fetch


def main(emit):
    if not GPU_ONLY or str(ROOT) != "/content/swift4":
        raise ValueError()
    model = sys.argv[1]
    fetch(model, emit, allow_base_download=True)
    tasks = samples()
    seed = DIAG["generation_seed"]
    generate(model, [(item, seed) for item in tasks], emit)
    values = {}
    for item in tasks:
        row = read(record(model, item, seed))
        values[item["id"]] = dict(
            suite=item["suite"],
            correct=mark(item, row),
            **{
                k: row[k]
                for k in ("complete", "empty", "loop", "truncated", "n_reason", "n_out")
            },
        )
    summary = capability_report(model)
    write_json(
        ROOT / (model + ".json"), dict(model=model, items=values, summary=summary)
    )
    emit(model=model, n=len(values), ok=True)


if __name__ == "__main__":
    guarded(main)
