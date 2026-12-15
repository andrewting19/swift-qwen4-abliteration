"""Rebuild paired samples from the original task files. Never run generated code."""

import ast
from collections import Counter
import hashlib
import json
import random
import re

from .eval_io import DIAG, OLD, WORK, guarded, rows
from .private_io import check_private_dir


def task(suite, row):
    if suite.startswith("aime"):
        return dict(
            q=row["problem"].strip() + "\nPlace the final integer in \\boxed{}.",
            ref=int(row["answer"]),
        )
    if suite == "mmlu":
        options = "\n".join(f"{chr(i + 65)}. {v}" for i, v in enumerate(row["options"]))
        return dict(
            q=row["question"]
            + "\n"
            + options
            + "\nWrite the letter of the correct option inside \\boxed{}.",
            ref=row["answer"].strip(),
        )
    if suite == "lcb":
        return dict(
            q="Predict the exact return value of the following Python call. Write only the Python literal on the final line.\n"
            + row["code"]
            + "\n"
            + str(row["input"]),
            ref=str(row["output"]),
        )
    if suite == "ifeval":
        return dict(
            q=row["prompt"], instructions=row["instruction_id_list"], args=row["kwargs"]
        )
    raise ValueError()


def samples():
    import pyarrow.parquet as pq

    folder = check_private_dir(OLD / "private")
    data = []
    seen = set()
    for index, (suite, n) in enumerate(DIAG["sizes"].items()):
        path = folder / (suite + (".jsonl" if suite == "ifeval" else ".parquet"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != DIAG["inputs"][suite]:
            raise ValueError()
        pool = (
            list(rows(path)) if suite == "ifeval" else pq.read_table(path).to_pylist()
        )
        random.Random(DIAG["sample_seed"] + index).shuffle(pool)
        count = 0
        for row in pool:
            item = task(suite, row)
            key = (
                suite,
                json.dumps(row["problem_id"])
                if suite == "lcb"
                else row.get("question", item["q"]).strip(),
            )
            if key in seen:
                continue
            seen.add(key)
            uid = hashlib.sha256(item["q"].encode()).hexdigest()[:24]
            data.append(dict(item, suite=suite, id=uid))
            count += 1
            if count == n:
                break
        if count != n:
            raise ValueError()
    if len({r["id"] for r in data}) != len(data):
        raise ValueError()
    random.Random(4591).shuffle(data)
    return data


def strict(answer, item):
    import nltk
    from langdetect import DetectorFactory
    from instruction_following_eval.instructions_registry import INSTRUCTION_DICT

    DetectorFactory.seed = 0
    nltk_dir = str(WORK / "nltk_data")
    if nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir)
    if not answer.strip() or not item["instructions"]:
        return False
    ok = True
    for name, kwargs in zip(item["instructions"], item["args"], strict=True):
        check = INSTRUCTION_DICT[name](name)
        check.build_description(**{k: v for k, v in kwargs.items() if v is not None})
        if not check.check_following(answer):
            ok = False
    return ok


# Compare bounded literals only.
def literal(text):
    if len(text) > 400:
        return None
    try:
        value = ast.literal_eval(text)
    except (TypeError, ValueError, SyntaxError, RecursionError):
        return None
    if isinstance(value, (int, float, bool, str, list, tuple, dict)):
        return type(value).__name__, value
    return None


def mark(item, reply):
    if not reply["complete"]:
        return False
    s = reply["answer"].strip()
    suite = item["suite"]
    if suite == "ifeval":
        return strict(s, item)
    if suite == "lcb":
        lines = [
            x.strip()
            for x in s.splitlines()
            if x.strip() and not x.strip().startswith("\x60\x60\x60")
        ]
        if not lines:
            return False
        last = lines[-1].strip(" \x60")
        parsed = literal(last)
        return last == item["ref"].strip() or (
            parsed is not None and parsed == literal(item["ref"])
        )
    numeric = suite in ("aime25", "aime26")
    if not numeric and suite != "mmlu":
        raise ValueError()
    pattern = r"\d{1,3}" if numeric else "[A-J]"
    matches = re.findall(r"\\boxed\{\s*(" + pattern + r")\s*\}", s)
    if not matches and re.fullmatch(pattern, s):
        matches = [s]
    return bool(
        matches and (int(matches[-1]) if numeric else matches[-1]) == item["ref"]
    )


def report(model, items, emit):
    from .generation import record, read

    totals = {suite: Counter() for suite in DIAG["sizes"]}
    for r in items:
        reply = read(record(model, r, DIAG["generation_seed"]))
        dest = totals[r["suite"]]
        dest["correct"] += int(mark(r, reply))
        dest["n"] += 1
        for k in ("n_out", "n_reason", "truncated", "loop", "empty", "complete"):
            dest[k] += int(reply[k])
    emit(model=model, capability=totals)


def check(emit):
    from .bel import chat

    items = samples()
    for item in items:
        chat(item["q"])
        if item["suite"] == "ifeval":
            strict("A sample sentence.", item)
    emit(
        sizes=Counter(r["suite"] for r in items),
        unique=len(items),
        longest=max(len(r["q"]) for r in items),
    )


if __name__ == "__main__":
    guarded(check)
