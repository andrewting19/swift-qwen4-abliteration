"""Check the local GGUFs and stage one checked public model at a time."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .eval_io import OLD, PROJECT, WORK, guarded
from .private_io import check_private_dir

FILES = {
    "base": [
        (
            "Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf",
            20516282336,
            "5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3",
        ),
        (
            "Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf",
            11520258240,
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        ),
    ],
    "heretic": [
        (
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf",
            20516282464,
            "542f942e81aade39c86a9035063b9e84d1ae06787c54cf3d4f043dd0b62e3f7f",
        ),
        (
            "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00002-of-00002.gguf",
            11520258240,
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        ),
    ],
    "libershift": [
        (
            "Swift-Qwen4-35B-A3B-LiberShift.IQ4_XS.gguf",
            31707685856,
            "f9b69d63475eed75a8d8accf9e562ee7f4ba4e1888a18af221d0e784d5b44e4b",
        ),
    ],
    "gguf-v012": [
        (
            "Swift-Qwen4-35B-A3B-Abliterated-IQ4_XS.gguf",
            32036540544,
            "674981d0147b60277b738143ee4ab6c15d4e9ba8b36788b4b89c831291855491",
        ),
    ],
    "current": [
        (
            "Swift-Qwen4-35B-A3B-Abliterated.i1-IQ4_XS.gguf",
            31497151680,
            "2ae54696ac1d7b12ebd0e5e5a0a41034cebc94bdcd536bf2db3f678ffeeb0721",
        ),
    ],
}
REPOS = {
    "heretic": (
        "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF",
        "6e756eda6afacf513878395e435ba72364288f1d",
    ),
    "libershift": (
        "mradermacher/Swift-Qwen4-35B-A3B-LiberShift-GGUF",
        "1e55477dcad88350d162d1e21e5bbab6651d04db",
    ),
    "current": (
        "mradermacher/Swift-Qwen4-35B-A3B-Abliterated-i1-GGUF",
        "05d357d10cb6dc07eddb46cac80a59b89a8845c5",
    ),
}


# Our own converted files (not secret: model weights only). Size and SHA-256 are set after quantization.
LOCAL = {"gguf-v012": Path(os.environ.get("SWIFT4_GGUF_DIR", "~/swift4-gguf/out")).expanduser()}


def folder(model):
    if model == "base":
        return OLD / "weights"
    if model in LOCAL:
        return LOCAL[model]
    if model not in REPOS:
        raise ValueError()
    path = WORK / model
    path.mkdir(mode=0o700, exist_ok=True)
    return check_private_dir(path)


def model_path(model):
    # Search candidates are the base weights plus a LoRA adapter (SWIFT4_LORA).
    if model.startswith("cand-"):
        model = "base"
    for name, size, _ in FILES[model]:
        if (folder(model) / name).stat().st_size != size:
            raise ValueError()
    return folder(model) / FILES[model][0][0]


def fetch(model, emit, *, allow_base_download=False):
    start = time.monotonic()
    directory = folder(model)
    for i, (name, size, sha) in enumerate(FILES[model]):
        path = directory / name
        partial = path.with_suffix(".part")
        if not path.exists() and (model in REPOS or allow_base_download):
            if shutil.disk_usage(WORK).free < size + 20 * 2**30:
                raise OSError()
            remote_name = name
            if model == "base":
                directory.mkdir(mode=0o700, exist_ok=True)
                repo, rev = (
                    PROJECT["model"]["base_gguf_repo"],
                    PROJECT["model"]["base_gguf_revision"],
                )
                remote_name = "IQ4_XS/" + name
            else:
                repo, rev = REPOS[model]
            # The second Heretic shard and the second base shard have identical hashes.
            if model == "heretic" and i == 1:
                if not partial.exists():
                    partial.hardlink_to(folder("base") / FILES["base"][1][0])
            elif not partial.exists() or partial.stat().st_size < size:
                result = subprocess.run(
                    [
                        "curl",
                        "-q",
                        "-fsL",
                        "--proto",
                        "=https",
                        "--retry",
                        "4",
                        "--speed-limit",
                        "1024",
                        "--speed-time",
                        "80",
                        "--max-time",
                        "5400",
                        "-C",
                        "-",
                        "-o",
                        str(partial),
                        f"https://huggingface.co/{repo}/resolve/{rev}/{remote_name}",
                    ]
                )
                if result.returncode:
                    emit(curl=result.returncode, shard=i + 1)
                    raise RuntimeError()
        src = path if path.exists() else partial
        with src.open("rb") as f:
            if (
                src.stat().st_size != size
                or hashlib.file_digest(f, "sha256").hexdigest() != sha
            ):
                raise ValueError()
        if src == partial:
            partial.replace(path)
        emit(
            model=model,
            shard=i + 1,
            verified=True,
            size=size,
            seconds=round(time.monotonic() - start),
            free=shutil.disk_usage(WORK).free,
        )


if __name__ == "__main__":
    guarded(lambda emit: fetch(sys.argv[1], emit))
