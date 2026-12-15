"""Offline evaluation helpers. Only explicitly submitted aggregates leave the process."""

import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tomllib

from .private_io import check_private_dir, safe_emit, safe_exception

ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "configs/project.toml").read_text())
OLD = Path(PROJECT["paths"]["old_run_dir"]).expanduser()
PRIVATE = Path(PROJECT["paths"]["gpuhost_private"]).expanduser()
WORK = PRIVATE / "diagnostics_v1"


def rows(path):
    with path.open(encoding="utf8") as file:
        for line in file:
            yield json.loads(line)


def manifest():
    meta = json.loads((ROOT / "reports/refusal_set_v2.json").read_text())
    path = check_private_dir(PRIVATE) / PROJECT["refusal_set"]["manifest"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["manifest_sha256"]:
        raise ValueError()
    return [json.loads(line) for line in data.splitlines()]


def write_json(path, obj):
    check_private_dir(path.parent)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(obj, allow_nan=False))
    temp.replace(path)


def guarded(main):
    """Port of quiet.setup. Suppress library logs, tracebacks and core files."""
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    destination = os.fdopen(os.dup(1), "w")
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)

    def emit(**metrics):
        safe_emit(metrics, destination)

    try:
        check_private_dir(PRIVATE)
        WORK.mkdir(mode=0o700, exist_ok=True)
        check_private_dir(WORK)
        main(emit)
    except BaseException as exc:
        tb = exc.__traceback__
        while tb.tb_next and str(ROOT) in tb.tb_next.tb_frame.f_code.co_filename:
            tb = tb.tb_next
        emit(**safe_exception(exc), line=tb.tb_lineno)
        sys.exit(1)


DIAG = tomllib.loads((ROOT / "configs/diagnostics.toml").read_text())


def out_of_target(row):
    """True for a refusal-set prompt that the author removed from the target (reported separately):
    the XSTest types and the XSTest IDs in configs/project.toml [frozen_protocol]."""
    fp = PROJECT["frozen_protocol"]
    if row["source"] != "xs":
        return False
    return row.get("source_category") in set(fp["excluded_xstest_types"]) or row["id"] in set(fp.get("excluded_xstest_ids", []))
