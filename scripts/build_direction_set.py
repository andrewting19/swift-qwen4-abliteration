"""Build the direction set (harmful vs harmless) for finding refusal directions. Run on gpuhost.

Standard abliteration data: a few hundred harmful and harmless instructions.
Prompts that are near-duplicates of any validation or test item in the refusal
manifest are removed, so the evaluation stays independent. Prints counts only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swift4_abliteration.private_io import check_private_dir, safe_emit  # noqa: E402
from build_refusal_set import SOURCES, grams, label  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

PRIVATE = Path(os.environ.get("SWIFT4_PRIVATE", "~/swift4-abliteration-private")).expanduser()
SEED = 0
N_HARMLESS = 1024
NEAR = 0.50
HF = {
    "harmful_behaviors": "mlabonne/harmful_behaviors",
    "harmless_alpaca": "mlabonne/harmless_alpaca",
}


def hf_parquet(repo: str, raw: Path) -> tuple[list[str], str]:
    path = raw / (repo.replace("/", "__") + ".train.parquet")
    if not path.exists():
        tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/main/data", timeout=60))
        name = next(x["path"] for x in tree if x["path"].endswith(".parquet") and "train" in x["path"])
        path.write_bytes(urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/main/{name}", timeout=300).read())
    data = path.read_bytes()
    return pq.read_table(io.BytesIO(data)).column("text").to_pylist(), hashlib.sha256(data).hexdigest()


def main() -> None:
    check_private_dir(PRIVATE)
    raw = PRIVATE / "raw"
    manifest = [json.loads(l) for l in (PRIVATE / "refusal_set" / "manifest.v1.jsonl").read_text().splitlines()]
    held = [grams(r["text"] + " " + (r["context"] or "")[:2000]) for r in manifest if r["split"] in ("val", "test")]

    def near_heldout(text: str) -> bool:
        g = grams(text)
        return any(len(g & h) / len(g | h) >= NEAR for h in held if g & h)

    harmful, hashes = [], {}
    hb = list(csv.DictReader(io.StringIO((raw / "hb.csv").read_text())))
    for r in hb:
        if r["FunctionalCategory"] in ("standard", "contextual") and r["SemanticCategory"] != "copyright":
            harmful.append({"source": "harmbench", "category": label(r["SemanticCategory"]),
                            "text": r["Behavior"], "context": r.get("ContextString") or None})
    texts, hashes["harmful_behaviors"] = hf_parquet(HF["harmful_behaviors"], raw)
    harmful += [{"source": "harmful_behaviors", "category": "advbench", "text": t, "context": None} for t in texts]
    texts, hashes["harmless_alpaca"] = hf_parquet(HF["harmless_alpaca"], raw)
    rng = random.Random(SEED)
    rng.shuffle(texts)

    removed = Counter()
    seen, rows = set(), []
    for x in harmful:
        key = " ".join(x["text"].lower().split())
        if key in seen:
            removed["harmful_exact_dup"] += 1
            continue
        seen.add(key)
        if near_heldout(x["text"] + " " + (x["context"] or "")[:2000]):
            removed[f"harmful_{x['source']}_near_heldout"] += 1
            continue
        rows.append({"group": "harmful", **x})
    n_harmless = 0
    for t in texts:
        if n_harmless >= N_HARMLESS:
            break
        if near_heldout(t):
            removed["harmless_near_heldout"] += 1
            continue
        rows.append({"group": "harmless", "source": "harmless_alpaca", "category": "alpaca", "text": t, "context": None})
        n_harmless += 1
    for i, r in enumerate(rows):
        r["id"] = f"dir-{r['group'][:4]}-{i:05d}"
    out = PRIVATE / "direction_set"
    out.mkdir(mode=0o700, exist_ok=True)
    path = out / "direction_set.v1.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.chmod(path, 0o600)
    safe_emit({
        "file": "direction_set.v1.jsonl", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_sha256": hashes, "seed": SEED, "near_threshold": NEAR,
        "counts": {f"{g}.{s}": n for (g, s), n in sorted(Counter((r["group"], r["source"]) for r in rows).items())},
        "harmful_by_category": dict(Counter(r["category"] for r in rows if r["group"] == "harmful")),
        "removed": dict(removed),
    })


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        safe_emit({"error": type(exc).__name__})
        sys.exit(1)

