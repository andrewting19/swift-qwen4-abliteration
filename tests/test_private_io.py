import os
import tempfile

import pytest

from swift4_abliteration.private_io import (
    PrivateLeakError,
    check_private_dir,
    check_safe,
    safe_emit,
    safe_exception,
)


def test_accepts_aggregates(capsys):
    safe_emit({"split": "dev", "n": 120, "refusal_rate": 0.25, "ids": ["hb-0001", "xs-0042"], "ok": True})
    assert '"n": 120' in capsys.readouterr().out


@pytest.mark.parametrize(
    "value",
    [
        "a dummy sentence with spaces",
        "x" * 65,
        {"note": "dummy text here"},
        ["fine", "not fine at all"],
        b"bytes",
    ],
)
def test_rejects_text(value):
    with pytest.raises(PrivateLeakError) as info:
        check_safe(value)
    assert "dummy" not in str(info.value)


def test_private_dir_mode():
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o755)
        with pytest.raises(PrivateLeakError):
            check_private_dir(d)
        os.chmod(d, 0o700)
        assert check_private_dir(d)


def test_safe_exception_hides_message():
    out = safe_exception(ValueError("dummy secret text"), "or-0007")
    assert out == {"error": "ValueError", "id": "or-0007"}

