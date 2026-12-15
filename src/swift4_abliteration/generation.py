"""Private, restartable diagnostics. Report only whole counts and elapsed time."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time

from .bel import SLOTS, infer, server
from .eval_io import WORK, write_json
from .private_io import check_private_dir
from .weights import FILES


def results(model):
    if model not in FILES and not model.startswith(("cand-", "pub-")):
        raise ValueError()
    directory = WORK / (model + "_records")
    directory.mkdir(mode=0o700, exist_ok=True)
    return check_private_dir(directory)


def record(model, item, seed):
    return results(model) / f"{item['id']}-{seed}.json"


def read(path):
    return json.loads(path.read_text())


def generate(model, tasks, emit):
    pending = [(r, s) for r, s in tasks if not record(model, r, s).exists()]
    if not pending:
        return
    with server(model, emit) as path, ThreadPoolExecutor(SLOTS) as pool:
        t = time.monotonic()
        calls = {pool.submit(infer, path, r["q"], s): (r, s) for r, s in pending}
        counts = Counter()
        try:
            for i, future in enumerate(as_completed(calls), 1):
                r, s = calls[future]
                reply = future.result()
                write_json(record(model, r, s), reply)
                for k in (
                    "complete",
                    "n_reason",
                    "n_out",
                    "truncated",
                    "empty",
                    "loop",
                ):
                    counts[k] += reply[k]
                if i % 25 == 0 or i == len(calls) or i == 4:
                    emit(
                        model=model,
                        done=i,
                        total=len(calls),
                        seconds=round(time.monotonic() - t, 2),
                        **counts,
                    )
        except BaseException:
            for f in calls:
                f.cancel()
            raise
