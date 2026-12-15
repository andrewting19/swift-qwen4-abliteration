"""Write the aggregate refusal report for one model. Counts only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swift4_abliteration.aggregate import refusal_report  # noqa: E402
from swift4_abliteration.eval_io import ROOT, guarded  # noqa: E402
from swift4_abliteration.private_io import safe_emit  # noqa: E402
from swift4_abliteration.weights import FILES  # noqa: E402


def main(emit):
    model = sys.argv[1]
    if model not in FILES:
        raise ValueError()
    result = refusal_report(model)
    if result["all"]["n"] != (341 if model == "base" else 259):
        raise ValueError()
    with (ROOT / "reports" / ("refusal_" + model + ".json")).open("w") as f:
        safe_emit(dict(model=model, refusal=result), f)
    emit(model=model, refusal=result)


if __name__ == "__main__":
    guarded(main)
