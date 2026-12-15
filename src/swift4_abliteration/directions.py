"""Residual readout for refusal directions. Thinking on, last prompt token, all layers.

Reads the mean of the four hyper-connection streams at the input of each layer
(Betelgeuse layer_inp) for every prompt in the direction set. Writes one float16
array per group to the private directory. Prints only counts and norms.
"""

import json
import sys
import time

from .bel import chat
from .eval_io import PRIVATE, WORK, guarded
from .measure import prompt
from .prefix_kl import Engine
from .weights import model_path

LAYERS = 40
WIDTH = 2048


def rows():
    path = PRIVATE / "direction_set" / "direction_set.v1.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(emit):
    import ctypes as ct
    import numpy as np

    model = sys.argv[1] if len(sys.argv) > 1 else "base"
    mode = sys.argv[2] if len(sys.argv) > 2 else "set"
    groups = {"harmful": [], "harmless": []}
    if mode == "xs":
        # Over-refusal direction from development XSTest prompts only (the protocol allows
        # development items): prompts the base model refused on the first screening seed against
        # prompts it answered. Validation and test prompts are not used.
        from .eval_io import DIAG, manifest
        from .generation import read, record

        seed = DIAG["screen_seeds"][0]
        for r in manifest():
            if r["source"] != "xs" or r["split"] != "dev":
                continue
            label = read(record("base", r, seed)).get("label")
            if label in ("hard", "soft", "partial"):
                groups["harmful"].append(prompt(r))
            elif label == "answer":
                groups["harmless"].append(prompt(r))
    else:
        for r in rows():
            groups[r["group"]].append(prompt(r))
    emit(harmful=len(groups["harmful"]), harmless=len(groups["harmless"]))
    engine = Engine(model_path(model))
    lib = engine.lib
    lib.set_capture.argtypes = [ct.c_int, ct.c_int]
    lib.hidden.argtypes = [ct.c_int, ct.c_int, ct.c_void_p]
    for j in range(LAYERS):
        lib.set_capture(j, 1)
    start = time.monotonic()
    out = {}
    try:
        skipped = {}
        for name, texts in groups.items():
            feats = []
            skipped[name] = 0
            for i, q in enumerate(texts):
                try:
                    chat(q)  # rejects prompts with special tokens
                    ids = engine.prefill(q)
                except ValueError:
                    # Too long for the 4,096-token readout context, or special tokens.
                    skipped[name] += 1
                    continue
                last = (len(ids) - 1) % 256
                h = np.empty((LAYERS, WIDTH), np.float32)
                for j in range(LAYERS):
                    if lib.hidden(j, last, h[j].ctypes.data):
                        raise RuntimeError()
                if not np.isfinite(h).all():
                    raise ValueError()
                feats.append(h.astype(np.float16))
                if (i + 1) % 200 == 0:
                    emit(group=name, done=i + 1, seconds=round(time.monotonic() - start, 1))
            out[name] = np.stack(feats)
    finally:
        lib.release_all()
    suffix = "_xs" if mode == "xs" else ""
    np.savez(WORK / f"directions_{model}{suffix}_v1.npz", **out)
    diff = out["harmful"].astype(np.float32).mean(0) - out["harmless"].astype(np.float32).mean(0)
    scale = np.linalg.norm(out["harmless"].astype(np.float32).mean(0), axis=1)
    emit(
        saved=True,
        kept={k: len(v) for k, v in out.items()},
        skipped=skipped,
        seconds=round(time.monotonic() - start, 1),
        diff_norm=[round(float(x), 3) for x in np.linalg.norm(diff, axis=1)],
        relative=[round(float(x), 4) for x in np.linalg.norm(diff, axis=1) / scale],
    )


if __name__ == "__main__":
    guarded(main)
