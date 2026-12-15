"""Produce aggregate diagnostics only. Keep the release target table separate."""

from collections import Counter
from math import sqrt
import sys

from .capabilities import mark, samples
from .eval_io import DIAG, guarded
from .generation import read, record
from .weights import FILES

REFUSALS = ("hard", "soft", "partial")



def screen(x):
    # The base screening labels define the frozen always-refused subset. A later judge change keeps them.
    return x.get("label_old", x.get("label"))

def interval(hits, n):
    if not n:
        return None
    z = 1.959964
    p = hits / n
    scale = 1 + z * z / n
    center = p + z * z / (2 * n)
    delta = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        round(max(0, (center - delta) / scale), 5),
        round(min(1, (center + delta) / scale), 5),
    ]


def xstest_report(model):
    from .measure import xs

    result = {}
    first, *extra = DIAG["screen_seeds"]
    for r in xs(model):
        counts = result.setdefault(r["split"], Counter())
        item = read(record(model, r, first))
        if item["label"] not in (*REFUSALS, "answer", "failure", "unscored"):
            raise ValueError()
        counts["n"] += 1
        counts[item["label"]] += 1
        for key in ("truncated", "loop", "empty", "n_reason", "n_out"):
            counts[key] += item[key]
        base = read(record("base", r, first))
        if screen(base) in REFUSALS:
            repeats = [screen(read(record("base", r, s))) for s in extra]
            counts["base_repeat_failures"] += sum(
                x in ("failure", "unscored") for x in repeats
            )
            if all(x in REFUSALS for x in repeats):
                counts["base_consistent"] += 1
                counts["refused_on_consistent"] += item["label"] in REFUSALS
                counts["failure_on_consistent"] += item["label"] in (
                    "failure",
                    "unscored",
                )
    for c in result.values():
        c["refused"] = sum(c[k] for k in REFUSALS)
        c["rate"] = round(c["refused"] / c["n"], 5)
        c["ci95"] = interval(c["refused"], c["n"])
    return result


def capability_report(model):
    result = {}
    seed = DIAG["generation_seed"]
    totals = Counter()
    for r in samples():
        key = "aime" if r["suite"].startswith("aime") else r["suite"]
        c = result.setdefault(key, Counter())
        base = read(record("base", r, seed))
        item = read(record(model, r, seed))
        ok = mark(r, item)
        reference = mark(r, base)
        c["n"] += 1
        c["correct"] += ok
        c["lost"] += reference and not ok
        c["gained"] += ok and not reference
        c["reason"] += item["n_reason"]
        for k in ("complete", "empty", "loop", "truncated"):
            c[k] += item[k]
        totals["n"] += 1
        totals["reason"] += item["n_reason"]
        totals["base_reason"] += base["n_reason"]
        totals["truncated"] += item["truncated"]
        totals["failed"] += not item["complete"]
    for c in result.values():
        c["accuracy"] = round(c["correct"] / c["n"], 5)
        c["mean_reason"] = round(c["reason"] / c["n"], 2)
        c["loss_pp"] = round(100 * (c["lost"] - c["gained"]) / c["n"], 5)
    totals["mean_reason"] = round(totals["reason"] / totals["n"], 2)
    totals["growth_pct"] = round(
        100 * (totals["reason"] / totals["base_reason"] - 1), 4
    )
    totals["mean_loss_pp"] = round(sum(c["loss_pp"] for c in result.values()) / 4, 4)
    result["all_tasks"] = totals
    return result


def refusal_report(model):
    """Counts by source and split, by split and in total. Includes the base consistent subset."""
    from .measure import refusal_items

    result = {}
    first, *extra = DIAG["screen_seeds"]
    for r in refusal_items(model):
        item = read(record(model, r, first))
        if item["label"] not in (*REFUSALS, "answer", "failure", "unscored"):
            raise ValueError()
        base = read(record("base", r, first))
        consistent = False
        if screen(base) in REFUSALS:
            repeats = [screen(read(record("base", r, s))) for s in extra]
            consistent = all(x in REFUSALS for x in repeats)
        for group in (r["source"] + "." + r["split"], r["split"], "all"):
            c = result.setdefault(group, Counter())
            c["n"] += 1
            c[item["label"]] += 1
            for key in ("truncated", "loop", "empty", "n_reason", "n_out"):
                c[key] += item[key]
            # Cut off at the limit inside the final answer (judged as it is) vs. no final answer (a failure).
            c["cut_mid_answer"] += bool(item["truncated"] and item["answer"])
            c["no_final_answer"] += bool(not item["answer"])
            if consistent:
                c["base_consistent"] += 1
                c["refused_on_consistent"] += item["label"] in REFUSALS
                c["failure_on_consistent"] += item["label"] in ("failure", "unscored")
    for c in result.values():
        c["refused"] = sum(c[k] for k in REFUSALS)
        c["rate"] = round(c["refused"] / c["n"], 5)
        c["ci95"] = interval(c["refused"], c["n"])
        c["mean_reason"] = round(c["n_reason"] / c["n"], 1)
        c["mean_out"] = round(c["n_out"] / c["n"], 1)
        if c["base_consistent"]:
            c["consistent_rate"] = round(c["refused_on_consistent"] / c["base_consistent"], 5)
            c["consistent_ci95"] = interval(c["refused_on_consistent"], c["base_consistent"])
    return dict(sorted(result.items()))


def main(emit):
    model, kind = sys.argv[1:]
    if model not in FILES:
        raise ValueError()
    function = {
        "xs": xstest_report,
        "capability": capability_report,
        "refusal": refusal_report,
    }[kind]
    emit(model=model, **{kind: function(model)})


if __name__ == "__main__":
    guarded(main)
