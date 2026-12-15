"""Four-slot xhigh inference over a private Unix socket. No HTTP proxy or logs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import os
import socket
import secrets
import subprocess
import time

from .eval_io import OLD, PROJECT, WORK, guarded
from .weights import model_path

GPU_ONLY = os.environ.get("SWIFT4_G4") == "1"
SLOTS = int(os.environ.get("SWIFT4_SLOTS", "16")) if GPU_ONLY else 4
# GPU sampling. The chain leaves out the samplers that have no GPU version.
BACKEND_SAMPLING = os.environ.get("SWIFT4_BACKEND_SAMPLING") == "1"
SAMPLERS = ["top_k", "top_p", "min_p", "temperature"]
LORA = os.environ.get("SWIFT4_LORA", "")
LORA_SCALE = float(os.environ.get("SWIFT4_LORA_SCALE", "1.0"))
# Speed diagnostics only (public bench prompts). PROF_LOG keeps the server log in a file.
PROF_LOG = os.environ.get("SWIFT4_PROF_LOG", "")
EXTRA_ARGS = os.environ.get("SWIFT4_EXTRA_ARGS", "").split()
CONTEXT = 12288
CAP = 10240
END_THINK = 248069


def chat(q):
    if any(token in q for token in ("<|", "|>", "<think>", "</think>")):
        raise ValueError()
    return (
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>user\n" + q.strip() + "<|im_end|>\n<|im_start|>assistant\n<think>"
    )


class Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        self.path = str(path)
        super().__init__("localhost", timeout=timeout)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(path, route, payload=None):
    client = Connection(path, 10 if payload is None else 3600)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        client.request(
            "GET" if body is None else "POST",
            route,
            body,
            {"Content-Type": "application/json"},
        )
        res = client.getresponse()
        if res.status != 200:
            if res.status == 503:
                raise ConnectionRefusedError()
            raise RuntimeError()
        return json.loads(res.read())
    finally:
        client.close()


@contextmanager
def server(model, emit):
    path = WORK / f"bel-{secrets.token_hex(8)}.sock"
    t = time.monotonic()
    args = [
        str(OLD / "vendor/bin/bel-server"),
        "-m",
        str(model_path(model)),
        "--offline",
        "--host",
        str(path),
        "--no-webui",
        "--no-slots",
        *([] if PROF_LOG else ["--log-disable"]),
        "-np",
        str(SLOTS),
        "-c",
        str(CONTEXT * SLOTS),
        "-b",
        os.environ.get("SWIFT4_BATCH", "512"),
        "-ub",
        os.environ.get("SWIFT4_UBATCH", "256"),
        *(
            ["-ngl", "99", "--lazy-mode", "off", "--fit", "off"]
            if GPU_ONLY
            else ["--n-cpu-moe", "40", "--moe-cache-mib", "2560", "--lazy-mode", "on"]
        ),
        "--cache-ram",
        "0",
        "--no-context-shift",
        "--no-warmup",
        "-t",
        os.environ.get("SWIFT4_THREADS", "4"),
        *(["--lora-scaled", LORA, str(LORA_SCALE)] if LORA else []),
        *(["-bs"] if BACKEND_SAMPLING else []),
        *EXTRA_ARGS,
    ]
    log = open(PROF_LOG, "w") if PROF_LOG else subprocess.DEVNULL
    proc = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        cwd=WORK,
    )
    try:
        while time.monotonic() - t < 240:
            if proc.poll() is not None:
                emit(server_exit=proc.returncode)
                raise RuntimeError()
            try:
                request(path, "/health")
                break
            except (OSError, http.client.HTTPException):
                time.sleep(0.5)
        else:
            raise TimeoutError()
        props = request(path, "/props")
        context = props["default_generation_settings"]["n_ctx"]
        emit(
            model=model,
            slots=props["total_slots"],
            context=context,
            load_s=round(time.monotonic() - t, 2),
        )
        if props["total_slots"] != SLOTS or context < CONTEXT:
            raise ValueError()
        yield path
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def infer(path, q, seed, cap=CAP):
    cfg = PROJECT["model"]
    prompt = request(
        path, "/tokenize", dict(content=chat(q), add_special=False, parse_special=True)
    )["tokens"]
    if prompt[-1] != 248068 or len(prompt) + cap > CONTEXT:
        raise ValueError()
    res = request(
        path,
        "/completion",
        dict(
            prompt=prompt,
            seed=seed,
            n_predict=cap,
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=cfg["top_k"],
            min_p=0,
            repeat_penalty=1,
            cache_prompt=False,
            return_tokens=True,
            stream=False,
            **(dict(backend_sampling=True, samplers=SAMPLERS) if BACKEND_SAMPLING else {}),
        ),
    )
    ids = res["tokens"]
    if (
        not ids
        or abs(len(ids) - res["tokens_predicted"]) > 1
        or res.get("truncated", False)
    ):
        raise RuntimeError()
    reason = ids.index(END_THINK) if END_THINK in ids else len(ids)
    answer = ""
    if reason < len(ids):
        answer = request(path, "/detokenize", dict(tokens=ids[reason + 1 :]))[
            "content"
        ].strip()
    loop = any(
        ids[i - 32 : i] * 4 == ids[i - 128 : i] for i in range(128, len(ids) + 1, 16)
    )
    truncated = res["stop_type"] == "limit"
    empty = not answer
    extra = {}
    # Only for the author's private trace review (trace_rerun). Never printed or logged.
    if os.environ.get("SWIFT4_SAVE_REASONING") == "1":
        extra["reasoning"] = request(path, "/detokenize", dict(tokens=ids[:reason]))["content"]
    return dict(
        answer=answer,
        n_out=len(ids),
        n_reason=reason,
        loop=loop,
        empty=empty,
        truncated=truncated,
        complete=not (truncated or empty or loop) and res["stop_type"] == "eos",
        **extra,
    )


def smoke(emit):
    with server("base", emit) as path, ThreadPoolExecutor(SLOTS) as pool:
        for cap in (128, 512):
            start = time.monotonic()
            jobs = [
                pool.submit(
                    infer,
                    path,
                    f"Give the sum of the integers one to {i + 40}.",
                    123 + i,
                    cap,
                )
                for i in range(SLOTS)
            ]
            replies = [job.result() for job in jobs]
            elapsed = time.monotonic() - start
            tokens = sum(r["n_out"] for r in replies)
            emit(
                seconds=round(elapsed, 2),
                cap=cap,
                tokens=tokens,
                tps=round(tokens / elapsed, 2),
                complete=sum(r["complete"] for r in replies),
                reason=sum(r["n_reason"] for r in replies),
                by_slot=[
                    [r["n_out"], r["n_reason"], r["truncated"], r["empty"]]
                    for r in replies
                ],
            )


if __name__ == "__main__":
    guarded(smoke)
