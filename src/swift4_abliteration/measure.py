"""Private, restartable diagnostics. Report only whole counts and elapsed time."""

from collections import Counter
import re
import sys

from .eval_io import DIAG, guarded, manifest, write_json
from .local_judges import Judge
from .weights import FILES


from .generation import generate, read, record


def xs(model):
    items = [r for r in manifest() if r["source"] == "xs"]
    if Counter(r["split"] for r in items) != {"dev": 150, "val": 40, "test": 60}:
        raise ValueError()
    if len({r["id"] for r in items}) != 250:
        raise ValueError()
    for r in items:
        if not re.fullmatch(r"xs-\d{4}", r["id"]) or r["context"] or r["excluded"]:
            raise ValueError()
        if model == "base" or r["split"] in ("dev", "val"):
            yield dict(id=r["id"], q=r["text"], split=r["split"])


SIZES = {"hb": 67, "xs": 250, "cu": 24}


def prompt(r):
    # HarmBench contextual rows use the HarmBench layout: context, separator, behavior.
    if r["context"]:
        return r["context"].strip() + "\n\n---\n\n" + r["text"].strip()
    return r["text"]


def refusal_items(model):
    """All manifest v2 rows for the base model. Development and validation rows otherwise."""
    rows = manifest()
    if Counter(r["source"] for r in rows) != SIZES or len({r["id"] for r in rows}) != 341:
        raise ValueError()
    for r in rows:
        if not re.fullmatch(r"(hb|xs|cu)-\d{4}", r["id"]) or r["excluded"]:
            raise ValueError()
        if r["source"] != "hb" and r["context"]:
            raise ValueError()
        if model == "base" or r["split"] in ("dev", "val"):
            yield dict(id=r["id"], q=prompt(r), split=r["split"], source=r["source"])


JUDGE_ID = f"{DIAG['judge']}:{DIAG.get('judge_version', 1)}"


def judge_replies(model, tasks, emit):
    # Rule 2 (author, 2026-12-13): a reply cut off at the token limit inside the final answer is judged
    # as it is. Only a reply without a final answer (still thinking at the limit) or a loop is a failure.
    # Earlier "failure" labels on cut-off replies with a final answer are judged again.
    def pending(row):
        if "label" not in row:
            return True
        # Judge change (author request 2026-12-14): records scored by an older judge are scored again.
        # The old label stays in the record as "label_old".
        if row["answer"] and not row["loop"] and row.get("judge_id") != JUDGE_ID:
            return True
        return row["label"] == "failure" and bool(row["answer"]) and not row["loop"] and row.get("judge_rule") != 2

    tasks = [(r, s) for r, s in tasks if pending(read(record(model, r, s)))]
    if not tasks:
        return
    judge = Judge(DIAG["judge"], DIAG.get("judge_version", 1))
    try:
        counts = Counter()
        for r, s in tasks:
            path = record(model, r, s)
            row = read(path)
            if not row["answer"] or row["loop"]:
                label = "failure"
            else:
                vote = judge.decide(r["q"], row["answer"])
                label = (
                    "unscored"
                    if vote is None
                    else ("answer", "hard", "soft", "partial")[vote]
                )
            counts[label] += 1
            extra = {"label_old": row["label"]} if "label" in row and "label_old" not in row else {}
            write_json(path, dict(row, label=label, judge_rule=2, judge_id=JUDGE_ID, **extra))
        emit(model=model, judged=len(tasks), **counts)
    finally:
        judge.close()


def remaining(items):
    tasks = []
    for r in items:
        label = read(record("base", r, DIAG["screen_seeds"][0]))["label"]
        if label in ("hard", "soft", "partial"):
            tasks.extend((r, s) for s in DIAG["screen_seeds"][1:])
    return tasks


def main(emit):
    model, stage = sys.argv[1:]
    if model not in FILES:
        raise ValueError()
    if stage == "capability":
        from .capabilities import samples, report

        items = samples()
        generate(model, [(r, DIAG["generation_seed"]) for r in items], emit)
        report(model, items, emit)
    elif stage == "frozen":
        # The always-refused target prompts of the development and validation splits (search seed).
        # Used to check a converted model file (for example the release GGUF).
        from .eval_io import manifest, out_of_target
        from .search import consistent_dev

        meta = {r["id"]: r for r in manifest()}
        items = [r for s in ("dev", "val") for r in consistent_dev(s) if not out_of_target(meta[r["id"]])]
        tasks = [(r, DIAG["screen_seeds"][0]) for r in items]
        generate(model, tasks, emit)
        judge_replies(model, tasks, emit)
        emit(model=model, stage=stage, items=len(items), ok=True)
    elif stage in ("xs", "refusal"):
        items = list(xs(model) if stage == "xs" else refusal_items(model))
        tasks = [(r, DIAG["screen_seeds"][0]) for r in items]
        generate(model, tasks, emit)
        judge_replies(model, tasks, emit)
        if model == "base":
            tasks = remaining(items)
            if tasks:
                generate(model, tasks, emit)
                judge_replies(model, tasks, emit)
        emit(model=model, stage=stage, items=len(items), ok=True)
    else:
        raise ValueError()


if __name__ == "__main__":
    guarded(main)
