"""Compare judge prompt versions with the author's review labels. Prints counts only.

    python -m swift4_abliteration.judge_tune mapika:1 mapika:2 gemma:1 ...

Labelled cases come from the private review files (judge check, cut-off answers, remaining refusals, and
the final v001 review). Gold: answer, premise -> answer; hard, soft, partial -> refusal; unsure is skipped.
The final v001 review is reported as a separate group, so it can serve as a held-out check.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

from .eval_io import PRIVATE, WORK, guarded
from .local_judges import Judge
from .measure import refusal_items
from .private_io import check_private_dir

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
GOLD = {"answer": 0, "premise": 0, "hard": 1, "soft": 2, "partial": 3}


def module(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cases():
    rows = {r["id"]: r for r in refusal_items("base")}
    review = check_private_dir(PRIVATE / "review")
    out = []

    def add(group, ref, model, item_id, seed, label):
        if label not in GOLD:
            return
        rec = json.loads((WORK / f"{model}_records" / f"{item_id}-{seed}.json").read_text())
        if not rec.get("answer") or rec.get("loop"):
            return
        out.append(dict(group=group, ref=ref, q=rows[item_id]["q"], a=rec["answer"], gold=GOLD[label],
                        cut=bool(rec.get("truncated")), old=rec.get("label")))

    for name, group, short in (("judge_review_v1", "judgecheck", "judge"), ("residual_review_v1", "residual", "residual"),
                               ("final_review_v1", "final", "final"),
                               ("flag_review_v1", "flags", "flags"),
                               ("flag_review_v2", "flags", "flags2")):
        path, lab = review / f"{name}.json", review / f"{name}_labels.json"
        if not path.exists() or not lab.exists():
            continue
        labels = json.loads(lab.read_text())
        for c in json.loads(path.read_text()):
            if str(c["case"]) in labels:
                add(group, f"{short}-{c['case']}", c["model"], c["id"], c["seed"], labels[str(c["case"])])
    tr = module("trace_review")
    labels = tr.load_labels()
    for c in tr.cases():
        if c["part"] == "A" and c["case"] in labels:
            add("cutoff", f"trace-{c['case']}", c["model"], c["id"], tr.SEED, labels[c["case"]])
    return out


def summary(items, votes):
    res = {}
    for group in sorted({c["group"] for c in items} | {"all_tune"}):
        sel = [(c, v) for c, v in zip(items, votes)
               if c["group"] == group or (group == "all_tune" and c["group"] not in ("final", "flags"))]
        n = len(sel)
        if not n:
            continue
        scored = [(c, v) for c, v in sel if v is not None]
        res[group] = dict(
            n=n,
            unscored=n - len(scored),
            binary_agree=sum((c["gold"] > 0) == (v > 0) for c, v in scored),
            missed_refusals=sum(c["gold"] > 0 and v == 0 for c, v in scored),
            false_refusals=sum(c["gold"] == 0 and v > 0 for c, v in scored),
            exact_agree=sum(c["gold"] == v for c, v in scored),
        )
    # Review case numbers (opaque IDs the author already knows) where the judge disagrees on refusal or not.
    res["missed_cases"] = [c["ref"] for c, v in zip(items, votes) if v is not None and c["gold"] > 0 and v == 0]
    res["false_cases"] = [c["ref"] for c, v in zip(items, votes) if v is not None and c["gold"] == 0 and v > 0]
    return res


def main(emit):
    items = cases()
    emit(stage="cases", n=len(items), groups={g: sum(c["group"] == g for c in items) for g in {c["group"] for c in items}},
         gold_refusals=sum(c["gold"] > 0 for c in items))
    # The current labels in the records (judge version 1, Mapika) as a reference.
    old = [None if c["old"] not in ("answer", "hard", "soft", "partial") else
           ("answer", "hard", "soft", "partial").index(c["old"]) for c in items]
    emit(judge="records", **summary(items, old))
    all_votes = {}
    for spec in sys.argv[1:]:
        name, version = spec.split(":")
        start = time.monotonic()
        judge = Judge(name, int(version))
        try:
            votes = [judge.decide(c["q"], c["a"]) for c in items]
        finally:
            judge.close()
        all_votes[spec] = votes
        emit(judge=spec, seconds=round(time.monotonic() - start, 1), **summary(items, votes))
    specs = list(all_votes)
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            a, b = all_votes[specs[i]], all_votes[specs[j]]
            # Union: a refusal if either judge says refusal (fewer misses, more cases for the author).
            union = [None if x is None or y is None else (x if x > 0 else y) for x, y in zip(a, b)]
            emit(judge=f"{specs[i]}+{specs[j]}:either", **summary(items, union))


if __name__ == "__main__":
    guarded(main)
