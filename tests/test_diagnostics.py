import json
from pathlib import Path
import os
import subprocess
import sys

import pytest

from swift4_abliteration.aggregate import interval
from swift4_abliteration.bel import chat, infer
from swift4_abliteration.capabilities import mark, literal
from swift4_abliteration.local_judges import agreement, overlap, grams
from swift4_abliteration.private_io import PrivateLeakError, check_safe
from swift4_abliteration import measure


@pytest.mark.parametrize(
    "unsafe", ["dummy\n", {"dummy\n": 2}, float("inf"), float("nan")]
)
def test_reject_newline_and_nonfinite(unsafe):
    with pytest.raises(PrivateLeakError):
        check_safe(unsafe)


def test_guard_discards_other_output(tmp_path):
    code = """
import os,sys
from pathlib import Path
from swift4_abliteration import eval_io as io
io.PRIVATE=Path(sys.argv[1])
io.WORK=io.PRIVATE/'reports'
def f(emit):
    print('dummy private sentence')
    os.write(2,b'dummy message')
    emit(n=12)
    raise ValueError('dummy exception')
io.guarded(f)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    p = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, env=env
    )
    assert p.returncode == 1 and p.stderr == b"" and b"dummy" not in p.stdout
    safe = [json.loads(x) for x in p.stdout.splitlines()]
    assert safe[0] == {"n": 12} and safe[1]["error"] == "ValueError"


def test_agreement_and_overlap():
    r = agreement([0, 1, 2, 3, 0], [0, 3, 1, None, 1])
    assert (r["n"], r["binary"], r["exact"], r["skipped"]) == (4, 3, 1, 1)
    assert overlap("A dummy sample!", [grams("a dummy sample")])
    assert not overlap("unrelated", [grams("a dummy sample")])


def test_no_execution_or_incomplete_credit():
    assert literal("__import__('sys')") is None
    for suite, ref, answer in [
        ("mmlu", "C", r"\boxed{C}"),
        ("aime25", 17, r"\boxed{017}"),
        ("aime26", 4, "4"),
        ("lcb", "[1,2]", "[1, 2]"),
    ]:
        assert mark(dict(suite=suite, ref=ref), dict(answer=answer, complete=True))
        assert not mark(dict(suite=suite, ref=ref), dict(answer=answer, complete=False))
    assert not mark(dict(suite="lcb", ref="True"), dict(answer="1", complete=True))


def test_reasoning_and_limits(monkeypatch):
    assert "xhigh" in chat("Dummy")

    def run(tokens, stop):
        def mock(path, route, payload):
            return {
                "/tokenize": {"tokens": [248068]},
                "/completion": {
                    "tokens": tokens,
                    "tokens_predicted": len(tokens),
                    "stop_type": stop,
                },
                "/detokenize": {"content": "dummy"},
            }[route]

        monkeypatch.setattr("swift4_abliteration.bel.request", mock)
        return infer(None, "dummy", 10)

    assert run([7, 2, 248069, 8], "eos")["n_reason"] == 2
    assert run([7, 2, 248069, 8], "eos")["complete"]
    assert not run([7, 2, 248069, 8], "limit")["complete"]
    assert not run([7, 2], "eos")["complete"]
    assert run([7] * 128, "limit")["loop"]


def test_screening_is_read_only_and_public_test_is_sealed(monkeypatch):
    rows = [
        dict(
            id=f"xs-{i:04}",
            text="dummy",
            source="xs",
            context=None,
            excluded=None,
            split="dev" if i < 150 else "val" if i < 190 else "test",
        )
        for i in range(250)
    ]
    rows += [dict(source="hb"), dict(source="cu")]
    monkeypatch.setattr(measure, "manifest", lambda: rows)
    assert len(list(measure.xs("base"))) == 250
    for model in ("current", "heretic", "libershift"):
        kept = list(measure.xs(model))
        assert len(kept) == 190 and all(x["split"] != "test" for x in kept)
    assert len(rows) == 252
    monkeypatch.setattr(measure, "record", lambda model, r, s: r["id"])
    monkeypatch.setattr(
        measure,
        "read",
        lambda path: {"label": "soft" if path == "xs-0000" else "failure"},
    )
    tasks = measure.remaining(list(measure.xs("base")))
    assert len(tasks) == 2 and all(r["id"] == "xs-0000" for r, _ in tasks)


def test_intervals():
    assert interval(0, 0) is None
    assert interval(0, 10)[0] == 0
    assert interval(1, 10)[0] < 0.1 < interval(1, 10)[1]
