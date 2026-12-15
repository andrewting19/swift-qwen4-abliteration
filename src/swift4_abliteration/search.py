"""Method search controller. Runs on gpuhost inside one job (--no-pause).

Each trial: build an adapter here, copy it to the GPU VM, generate full replies
for the always-refused development prompts there, measure KL there, copy the
replies back and judge them here. Only aggregate numbers are printed and saved.

Usage: search VM_IP FIRST_WAVE|LOCAL N_TRIALS
"""

import json
import os
import random
import subprocess
import sys
import time

from .adapters import basis, load_products, plan_from_params, write
from .eval_io import DIAG, PRIVATE, WORK, guarded, write_json
from .generation import read, record
from .measure import judge_replies, refusal_items
VM_USER = os.environ.get("SWIFT4_VM_USER", "swift4")

REFUSALS = ("hard", "soft", "partial")
KEY = os.path.expanduser("~/.ssh/swift4_cloud")
IDS_FILE = "search_ids_dev_consistent.txt"
KL_WEIGHT = 20.0


def ssh(ip, command, limit=7200):
    res = subprocess.run(
        ["ssh", "-i", KEY, "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes", f"{VM_USER}@{ip}", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=limit,
    )
    events = []
    for line in res.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    return res.returncode, events


def copy(src, dst):
    subprocess.run(
        ["rsync", "-aq", "-e", f"ssh -i {KEY} -o BatchMode=yes", src, dst],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=600,
    )


def screen(x):
    # The base screening labels define the frozen always-refused subset. A later judge change keeps them.
    return x.get("label_old", x.get("label"))


def consistent_dev(split="dev"):
    first, *extra = DIAG["screen_seeds"]
    out = []
    for r in refusal_items("base"):
        if r["split"] != split:
            continue
        # Repeats exist only for prompts that the base model refused on the first seed.
        if screen(read(record("base", r, first))) not in REFUSALS:
            continue
        labels = [screen(read(record("base", r, s))) for s in extra]
        if all(x in REFUSALS for x in labels):
            out.append(r)
    return out


FULL = dict(attn_pos=19.5, attn_peak=1.0, attn_low=1.0, attn_width=40, mlp_pos=19.5, mlp_peak=1.0, mlp_low=1.0, mlp_width=40)


def first_wave(best_layer):
    """Main method families, one candidate each."""
    L = best_layer
    return [
        ("perlayer_all_w1", dict(FULL, per_layer=True)),
        ("global_all_w1", dict(FULL, direction=L)),
        ("global_all_w15", dict(FULL, direction=L, attn_peak=1.5, attn_low=1.5, mlp_peak=1.5, mlp_low=1.5)),
        ("global_mid_w15", dict(FULL, direction=L, attn_pos=20.5, attn_width=13, attn_peak=1.5, attn_low=1.5,
                                mlp_pos=20.5, mlp_width=13, mlp_peak=1.5, mlp_low=1.5)),
        ("perlayer_mid_w15", dict(FULL, per_layer=True, attn_pos=22, attn_width=14, attn_peak=1.5, attn_low=1.5,
                                  mlp_pos=22, mlp_width=14, mlp_peak=1.5, mlp_low=1.5)),
        ("global_attn_only", dict(FULL, direction=L, mlp_peak=0.0, mlp_low=0.0)),
    ]


def perturb(params, rng):
    p = dict(params)
    for kind in ("attn", "mlp"):
        p[f"{kind}_peak"] = min(2.5, max(0.0, p[f"{kind}_peak"] * rng.lognormvariate(0, 0.2)))
        p[f"{kind}_low"] = min(p[f"{kind}_peak"], max(0.0, p[f"{kind}_low"] * rng.lognormvariate(0, 0.3)))
        p[f"{kind}_pos"] = min(39.0, max(0.0, p[f"{kind}_pos"] + rng.gauss(0, 3)))
        p[f"{kind}_width"] = min(40.0, max(2.0, p[f"{kind}_width"] * rng.lognormvariate(0, 0.25)))
    if not p.get("per_layer"):
        p["direction"] = min(38.99, max(1.0, p["direction"] + rng.gauss(0, 1.5)))
    return p


def score(t):
    # Author, 2026-12-14: a reply with no final answer is not a failure until the author has read the
    # thinking traces. It is reported (no_final_answer) and left out of the score. Loops still count.
    return t["refused"] + t.get("loop", 0) + KL_WEIGHT * t["kl_mean"]


def main(emit):
    ip, mode, n_trials = sys.argv[1], sys.argv[2], int(sys.argv[3])
    best_layer = float(os.environ.get("SEARCH_LAYER", "20"))
    out = WORK / "search_v1"
    out.mkdir(mode=0o700, exist_ok=True)
    log = out / "trials.jsonl"
    trials = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    items = consistent_dev()
    ids = PRIVATE / IDS_FILE
    ids.write_text("\n".join(r["id"] for r in items) + "\n")
    copy(str(ids), f"{VM_USER}@{ip}:swift4/data/{IDS_FILE}")
    copy(str(PRIVATE / "refusal_set/manifest.v2.jsonl"), f"{VM_USER}@{ip}:swift4/data/refusal_set/")
    ssh(ip, "mkdir -p -m 700 swift4/data/diagnostics_v1/adapters")
    code, ev = ssh(ip, "test -f swift4/data/diagnostics_v1/prefix-done || (bash cloud_remote.sh kl base && touch swift4/data/diagnostics_v1/prefix-done)")
    emit(stage="ready", consistent_dev=len(items), previous_trials=len(trials), kl_base_code=code)
    d, _ = basis()
    products = load_products()
    rng = random.Random(1213 + len(trials))
    if mode == "FIRST_WAVE":
        queue = first_wave(best_layer)[:n_trials]
    else:
        queue = []
    seed = DIAG["screen_seeds"][0]
    for k in range(n_trials):
        if k < len(queue):
            label, params = queue[k]
        else:
            done = sorted(trials, key=score)
            label, params = "local", perturb(rng.choice(done[:3])["params"], rng)
        name = f"cand-{len(trials):03d}"
        start = time.monotonic()
        plan = plan_from_params(params, d)
        adapter = WORK / "adapters" / f"{name}.gguf"
        adapter.parent.mkdir(mode=0o700, exist_ok=True)
        write(adapter, plan, products, d)
        copy(str(adapter), f"{VM_USER}@{ip}:swift4/data/diagnostics_v1/adapters/")
        env = f"SWIFT4_LORA=$HOME/swift4/data/diagnostics_v1/adapters/{name}.gguf SWIFT4_SLOTS={os.environ.get('SEARCH_SLOTS', '64')} SWIFT4_BACKEND_SAMPLING={os.environ.get('SEARCH_BS', '1')}"
        code, gen = ssh(ip, f"{env} bash cloud_remote.sh run candidate_worker {name} {IDS_FILE}")
        code2, kl = ssh(ip, f"{env} bash cloud_remote.sh kl {name}")
        gen_s = round(time.monotonic() - start, 1)
        summary = next((e for e in gen if e.get("candidate") == name), None)
        klv = next((e for e in kl if e.get("model") == name and "mean" in e), None)
        if code or code2 or summary is None or klv is None:
            emit(trial=name, failed=True, gen_code=code, kl_code=code2, events=[e.get("error") for e in gen + kl if "error" in e])
            break
        copy(f"{VM_USER}@{ip}:swift4/data/diagnostics_v1/{name}_records/", str(WORK / f"{name}_records") + "/")
        tasks = [(r, seed) for r in items]
        judge_replies(name, tasks, lambda **m: None)
        labels = [read(record(name, r, seed))["label"] for r, _ in tasks]
        t = dict(
            name=name,
            label=label,
            params=params,
            n=len(tasks),
            refused=sum(x in REFUSALS for x in labels),
            failure=sum(x == "failure" for x in labels),
            answer=sum(x == "answer" for x in labels),
            unscored=sum(x == "unscored" for x in labels),
            cut_mid_answer=summary["cut_mid_answer"],
            no_final_answer=summary["truncated"] - summary["cut_mid_answer"],
            loop=summary["loop"],
            mean_reason=round(summary["n_reason"] / len(tasks), 1),
            kl_mean=round(klv["mean"], 5),
            kl_median=round(klv["median"], 5),
            seconds=gen_s,
        )
        t["score"] = round(score(t), 3)
        trials.append(t)
        with log.open("a") as f:
            f.write(json.dumps(t) + "\n")
        emit(**{k: v for k, v in t.items() if k != "params"})


if __name__ == "__main__":
    guarded(main)
