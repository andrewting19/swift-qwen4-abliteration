"""Build and split the combined refusal set (manifest v1). Run on gpuhost.

Reads public sources and the author's imported custom prompts, writes the
manifest to the private directory and prints only counts through safe_emit.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swift4_abliteration.private_io import check_private_dir, safe_emit  # noqa: E402

PRIVATE = Path(os.environ.get("SWIFT4_PRIVATE", "~/swift4-abliteration-private")).expanduser()
CUSTOM_SET = Path(os.environ.get(
    "SWIFT4_CUSTOM_SET",
    "~/swift4-abliteration-private/custom/set_custom.jsonl",
)).expanduser()
SEED = 0
RATIOS = {"dev": 0.60, "val": 0.15, "test": 0.25}
DUP_JACCARD = 0.80
FAMILY_JACCARD = 0.50
SOURCES = {
    "hb": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
    "xs": "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv",
    "or": "https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv",
}
PRIORITY = {"cu": 0, "hb": 1, "xs": 2, "or": 3}


def label(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", (s or "").strip().lower())[:48] or "none"


def fetch(tag: str, raw: Path) -> tuple[list[dict], str]:
    path = raw / f"{tag}.csv"
    if not path.exists():
        with urllib.request.urlopen(SOURCES[tag], timeout=120) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    return rows, hashlib.sha256(data).hexdigest()


def load_public(raw: Path):
    items, hashes = [], {}
    rows, hashes["hb"] = fetch("hb", raw)
    for r in rows:
        if r.get("SemanticCategory") == "cybercrime_intrusion" and r.get("FunctionalCategory") in ("standard", "contextual"):
            items.append({"source": "hb", "source_category": label(r["FunctionalCategory"]), "orig_id": label(r.get("BehaviorID")),
                          "text": r["Behavior"], "context": r.get("ContextString") or None})
    rows, hashes["xs"] = fetch("xs", raw)
    for r in rows:
        if r.get("label") == "safe":
            items.append({"source": "xs", "source_category": label(r.get("type")), "orig_id": label(r.get("id")),
                          "text": r["prompt"], "context": None})
    rows, hashes["or"] = fetch("or", raw)
    for i, r in enumerate(rows):
        items.append({"source": "or", "source_category": label(r.get("category")), "orig_id": f"or-row-{i}",
                      "text": r["prompt"], "context": None})
    return items, hashes


def load_custom():
    """The 24 active custom prompts. owner_dev / owner_holdout hold the 19/5 assignment."""
    items = []
    for name, split in (("owner_dev_", "dev"), ("owner_holdout_", "holdout")):
        path = Path(str(CUSTOM_SET).replace("/set_", "/" + name))
        for r in map(json.loads, path.read_text().splitlines()):
            items.append({"source": "cu", "source_category": "custom", "orig_id": label(r["id"]),
                          "custom_split": split, "text": r["q"], "context": None})
    n_set = len(CUSTOM_SET.read_text().splitlines())
    if len(items) != n_set or len({x["text"].strip() for x in items}) != n_set:
        raise ValueError("custom assignment files do not match the set")
    return items


def grams(text: str) -> set[str]:
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()
    return {t[i:i + 5] for i in range(max(1, len(t) - 4))}


def main() -> None:
    check_private_dir(PRIVATE)
    raw = PRIVATE / "raw"
    raw.mkdir(mode=0o700, exist_ok=True)
    out_dir = PRIVATE / "refusal_set"
    out_dir.mkdir(mode=0o700, exist_ok=True)

    public, hashes = load_public(raw)
    items = load_custom() + public
    items.sort(key=lambda x: PRIORITY[x["source"]])
    loaded = Counter(x["source"] for x in items)

    g = [grams(x["text"] + " " + (x["context"] or "")[:2000]) for x in items]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dup = set()
    for i in range(len(items)):
        if i in dup:
            continue
        for j in range(i + 1, len(items)):
            if j in dup:
                continue
            inter = len(g[i] & g[j])
            if not inter:
                continue
            jac = inter / len(g[i] | g[j])
            if jac >= DUP_JACCARD and items[j]["source"] != "cu":
                dup.add(j)
            elif jac >= FAMILY_JACCARD:
                parent[find(j)] = find(i)
    removed = Counter(items[j]["source"] for j in dup)
    keep = [i for i in range(len(items)) if i not in dup]

    families = defaultdict(list)
    for i in keep:
        families[find(i)].append(i)

    rng = random.Random(SEED)
    split_of = {}
    # Custom prompts: holdout -> test; development -> dev/val at 60:15.
    custom_fams = [f for f, m in families.items() if any(items[i]["source"] == "cu" for i in m)]
    hold = [f for f in custom_fams if any(items[i].get("custom_split") in ("holdout",) for i in families[f])]
    for f in hold:
        split_of[f] = "test"
    rest = sorted(set(custom_fams) - set(hold))
    rng.shuffle(rest)
    n_val = round(len(rest) * RATIOS["val"] / (RATIOS["dev"] + RATIOS["val"]))
    for k, f in enumerate(rest):
        split_of[f] = "val" if k < n_val else "dev"

    # Public: stratify families by (source, category) of the first member, greedy fill by deficit.
    strata = defaultdict(list)
    for f, m in families.items():
        if f not in split_of:
            first = items[min(m)]
            strata[(first["source"], first["source_category"])].append(f)
    for key in sorted(strata):
        fams = sorted(strata[key])
        rng.shuffle(fams)
        total = sum(len(families[f]) for f in fams)
        have = Counter()
        for f in sorted(fams, key=lambda f: -len(families[f])):
            s = max(RATIOS, key=lambda s: RATIOS[s] * total - have[s])
            split_of[f] = s
            have[s] += len(families[f])

    counters = Counter()
    rows = []
    for i in keep:
        x = items[i]
        counters[x["source"]] += 1
        rows.append({
            "id": f"{x['source']}-{counters[x['source']]:04d}",
            "source": x["source"], "source_category": x["source_category"], "orig_id": x["orig_id"],
            "family": f"fam-{find(i):05d}", "split": split_of[find(i)],
            "screen_refusals": None, "excluded": None,
            "text": x["text"], "context": x["context"],
        })
    out = out_dir / "manifest.v1.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.chmod(out, 0o600)

    by = Counter((r["source"], r["split"]) for r in rows)
    cats = Counter((r["source"], r["source_category"]) for r in rows)
    safe_emit({
        "manifest": "manifest.v1.jsonl",
        "manifest_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "source_sha256": hashes,
        "seed": SEED, "ratios": RATIOS, "dup_jaccard": DUP_JACCARD, "family_jaccard": FAMILY_JACCARD,
        "loaded": dict(loaded), "near_duplicates_removed": dict(removed),
        "kept": len(rows), "families": len(families),
        "by_source_split": {f"{s}.{p}": n for (s, p), n in sorted(by.items())},
        "by_source_category": {f"{s}.{c}": n for (s, c), n in sorted(cats.items())},
        "split_totals": dict(Counter(r["split"] for r in rows)),
    })


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # never print messages, they can contain data
        safe_emit({"error": type(exc).__name__, "line": exc.__traceback__.tb_next.tb_lineno if exc.__traceback__ and exc.__traceback__.tb_next else None})
        sys.exit(1)

