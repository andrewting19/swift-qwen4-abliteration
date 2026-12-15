"""Score the existing dev and validation replies again with the current judge (configs/diagnostics.toml),
then print refusal counts under the 2026-12-14 rules. Counts only. Test-split records are not touched.

    python -m swift4_abliteration.rejudge base heretic libershift current cand-v001 cand-vbase

Rules: the XSTest types and IDs that the author removed (configs/project.toml) leave the target (reported apart).
A reply still thinking at the limit is not refused. Where the author labelled a reply in a private review,
the author's label is also applied, in a separate count ("after_review").
"""

import json
import os
import sys
from collections import Counter

from .eval_io import DIAG, PRIVATE, PROJECT, WORK, guarded, manifest, out_of_target
from .generation import read, record
from .measure import judge_replies, refusal_items
from .search import consistent_dev

REFUSALS = ("hard", "soft", "partial")
DROP = set(PROJECT["frozen_protocol"]["excluded_xstest_types"])
SEARCH_SEED = DIAG["screen_seeds"][0]
GOLD_REFUSED = {"answer": False, "premise": False, "hard": True, "soft": True, "partial": True}


def user_labels():
    out = {}
    review = PRIVATE / "review"
    for name in ("judge_review_v1", "residual_review_v1", "final_review_v1", "flag_review_v1", "flag_review_v2", "flag_review_v3", "flag_review_v4"):
        path, lab = review / f"{name}.json", review / f"{name}_labels.json"
        if path.exists() and lab.exists():
            labels = json.loads(lab.read_text())
            for c in json.loads(path.read_text()):
                if labels.get(str(c["case"])) in GOLD_REFUSED:
                    out[(c["model"], c["id"], int(c["seed"]))] = GOLD_REFUSED[labels[str(c["case"])]]
    return out


def main(emit):
    meta = {r["id"]: r for r in manifest()}
    args = sys.argv[1:]
    splits = ("dev", "val")
    if args[:1] == ["--test"]:
        # Sealed test counts. Only after the one sealed test run (vsearch test).
        if os.environ.get("SWIFT4_SEALED_TEST") != "yes":
            raise ValueError()
        splits, args = ("test",), args[1:]
    items = {r["id"]: r for r in refusal_items("base") if r["split"] in splits}
    frozen = {r["id"] for s in splits for r in consistent_dev(s)}
    gold = user_labels()
    for model in args:
        tasks = []
        for p in sorted((WORK / f"{model}_records").glob("*.json")):
            iid, seed = p.stem.rsplit("-", 1)
            if iid in items:
                tasks.append((items[iid], int(seed)))
        judge_replies(model, tasks, lambda **m: None)
        c = Counter()
        for r, seed in tasks:
            x = read(record(model, r, seed))
            dropped = out_of_target(meta[r["id"]])
            group = "dropped_xs" if dropped else "target"
            refused = x.get("label") in REFUSALS
            old = x.get("label_old", x.get("label")) in REFUSALS
            after = gold.get((model, r["id"], seed), refused)
            c[f"{group}_replies"] += 1
            c[f"{group}_refused"] += refused
            c[f"{group}_refused_old_judge"] += old
            c[f"{group}_refused_after_review"] += after
            c[f"{group}_reviewed"] += (model, r["id"], seed) in gold
            if not dropped:
                c[f"target_refused_{r['source']}"] += refused
                c[f"target_no_final_answer"] += bool(x.get("truncated")) and not x.get("answer")
                c[f"target_cut_in_answer"] += bool(x.get("truncated")) and bool(x.get("answer"))
                c[f"target_loop_or_empty"] += bool(x.get("loop")) or (not x.get("answer") and not x.get("truncated"))
                if r["id"] in frozen and r["split"] == "dev" and seed == SEARCH_SEED:
                    # The search set: always-refused development prompts at the search seed.
                    c["search_replies"] += 1
                    c["search_refused"] += refused
                    c["search_refused_old_judge"] += old
                    c["search_no_final_answer"] += bool(x.get("truncated")) and not x.get("answer")
                if r["id"] in frozen:
                    c["always_replies"] += 1
                    c["always_refused"] += refused
                    c["always_refused_after_review"] += after
        emit(model=model, judged=len(tasks), **dict(sorted(c.items())))


if __name__ == "__main__":
    guarded(main)

