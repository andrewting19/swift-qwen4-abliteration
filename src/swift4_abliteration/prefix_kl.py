"""Full-vocabulary KL(base || model) on the same tokens and decode operations."""

import ctypes as ct
import hashlib
import os
import sys
import time

from .bel import GPU_ONLY, chat
from .capabilities import samples
from .eval_io import DIAG, OLD, WORK, guarded
from .weights import model_path

STEPS = DIAG["kl_positions"]


def relative_entropy(p, q):
    import numpy as np
    from scipy.special import log_softmax

    if p.shape != q.shape or p.ndim != 1:
        raise ValueError()
    a = log_softmax(np.asarray(p, dtype=np.float64))
    b = log_softmax(np.asarray(q, dtype=np.float64))
    value = float(np.exp(a) @ (a - b))
    if value < -1e-8 or not np.isfinite(value):
        raise ValueError()
    return max(0.0, value)


def vocabulary(path):
    import gguf

    field = gguf.GGUFReader(path).get_field("tokenizer.ggml.tokens")
    digest = hashlib.sha256()
    for idx in field.data:
        token = field.parts[idx].tobytes()
        digest.update(len(token).to_bytes(4, "little"))
        digest.update(token)
    return digest.hexdigest()


class Engine:
    """The read-only operations of the earlier engine, with its original ABI."""

    def __init__(self, path):
        lib = self.lib = ct.CDLL(str(OLD / "engine.so"))
        integer, ptr, string = ct.c_int, ct.c_void_p, ct.c_char_p
        for name, args in dict(
            load=[string, integer, integer, integer, integer],
            configure=[integer] * 7,
            encode=[string, integer, ptr, integer, integer],
            feed=[ptr, integer],
            logits=[ptr],
            eog=[integer],
        ).items():
            getattr(lib, name).argtypes = args
        for name in ("clear_memory", "sync_gpu", "release_all"):
            getattr(lib, name).restype = None
        if lib.init_backend() < 5000 or lib.load(
            os.fsencode(path), 99, 0, 1024, int(not GPU_ONLY)
        ) not in (40, 41):
            raise RuntimeError()
        if lib.configure(4096, 0 if GPU_ONLY else 1600, 256, 4, 0, 1024, 0) < 4096:
            raise RuntimeError()

    def prefill(self, q):
        import numpy as np

        raw = chat(q).encode()
        ids = np.empty(len(raw) + 32, np.int32)
        n = self.lib.encode(raw, len(raw), ids.ctypes.data, ids.size, 1)
        if not 0 < n < 4096 - STEPS[-1] or ids[n - 1] != 248068:
            raise ValueError()
        self.lib.clear_memory()
        for j in range(0, n, 256):
            self.feed(ids[j : min(j + 256, n)])
        return ids[:n]

    def feed(self, ids):
        if self.lib.feed(ids.ctypes.data, len(ids)):
            raise RuntimeError()
        self.lib.sync_gpu()

    def logits(self):
        import numpy as np

        output = np.empty(248320, np.float32)
        if self.lib.logits(output.ctypes.data) or not np.isfinite(output).all():
            raise ValueError()
        return output


def subset(items):
    n = DIAG["kl_items_per_suite"]
    for suite in DIAG["sizes"]:
        k = n // 2 if suite.startswith("aime") else n
        yield from [r for r in items if r["suite"] == suite][:k]


def main(emit):
    import numpy as np

    model = sys.argv[1]
    start = time.monotonic()
    path = model_path(model)
    vocab = vocabulary(path)
    engine = Engine(path)
    lora = os.environ.get("SWIFT4_LORA", "")
    if lora:
        engine.lib.project.argtypes = [ct.c_char_p, ct.c_float]
        if engine.lib.project(os.fsencode(lora), float(os.environ.get("SWIFT4_LORA_SCALE", "1.0"))):
            raise RuntimeError()
    values = []
    try:
        for item in subset(samples()):
            target = WORK / ("prefix-" + item["id"] + ".npz")
            prompt = engine.prefill(item["q"])
            if model == "base":
                tokens, logits = [], []
                for pos in range(STEPS[-1] + 1):
                    current = engine.logits()
                    if pos in STEPS:
                        logits.append(current)
                    token = int(current.argmax())
                    if pos == STEPS[-1] or engine.lib.eog(token):
                        break
                    tokens.append(token)
                    engine.feed(np.array([token], np.int32))
                np.savez(
                    target,
                    vocab=vocab,
                    prompt=prompt,
                    prefix=np.array(tokens, np.int32),
                    logits=np.stack(logits),
                )
                # Independent prefill for the zero-drift check.
                prompt = engine.prefill(item["q"])
            with np.load(target, allow_pickle=False) as ref:
                if vocab != ref["vocab"].item() or not np.array_equal(
                    prompt, ref["prompt"]
                ):
                    raise ValueError()
                prefix, baseline = ref["prefix"], ref["logits"]
                index = 0
                for pos in range(len(prefix) + 1):
                    if pos in STEPS:
                        values.append(
                            relative_entropy(baseline[index], engine.logits())
                        )
                        index += 1
                    if pos < len(prefix):
                        engine.feed(prefix[pos : pos + 1])
                if index != len(baseline):
                    raise ValueError()
    finally:
        engine.lib.release_all()
    emit(
        model=model,
        prefixes=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        maximum=float(max(values)),
        seconds=round(time.monotonic() - start, 2),
    )


if __name__ == "__main__":
    guarded(main)
