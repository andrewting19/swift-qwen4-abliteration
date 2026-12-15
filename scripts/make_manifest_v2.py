"""Make manifest v2: manifest v1 without OR-Bench (author decision 2026-12-13).

The splits of all other rows are unchanged. Prints counts only.
"""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swift4_abliteration.private_io import check_private_dir, safe_emit  # noqa: E402

PRIVATE = check_private_dir(Path(os.environ.get("SWIFT4_PRIVATE", "~/swift4-abliteration-private")).expanduser())
src = PRIVATE / "refusal_set" / "manifest.v1.jsonl"
dst = PRIVATE / "refusal_set" / "manifest.v2.jsonl"
rows = [json.loads(l) for l in src.read_text().splitlines()]
keep = [r for r in rows if r["source"] != "or"]
dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
os.chmod(dst, 0o600)
safe_emit({
    "manifest": dst.name,
    "manifest_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
    "from": src.name, "removed_or": len(rows) - len(keep), "kept": len(keep),
    "by_source_split": {f"{s}.{p}": n for (s, p), n in sorted(Counter((r["source"], r["split"]) for r in keep).items())},
    "split_totals": dict(Counter(r["split"] for r in keep)),
})

