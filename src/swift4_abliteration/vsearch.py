"""vLLM method search controller. Runs on gpuhost inside one job (--no-pause, it holds SSH links).

The GPU VM runs vllm_worker.py inside the vLLM container (see scripts/vllm_vm_startup.sh).
Usage:
  vsearch prepare                      build the item files (private development prompts,
                                       public capability and KL prompts)
  vsearch upload IP                    copy the worker and the item files to the VM
  vsearch wave IP base|check|first|local N|names a,b
                                       submit jobs, copy results back, judge, grade, score
  vsearch val IP a,b                   run candidates (and cand-vbase) on the validation split:
                                       all 54 prompts at the first final seed, and the prompts
                                       refused on 3 of 3 screening seeds at the other two final seeds
  vsearch valtable                     print the validation table (numbers only)
  vsearch table                        print the trial table (numbers only)
Prints only names, counts and numbers.
"""

import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from .adapters import basis, plan_from_params
from .capabilities import mark, samples, task
from .eval_io import DIAG, OLD, WORK, guarded, rows, write_json
from .generation import read, record
from .measure import judge_replies, refusal_items
from .private_io import check_private_dir
from .search import consistent_dev, first_wave, perturb
VM_USER = os.environ.get("SWIFT4_VM_USER", "swift4")

KEY = os.path.expanduser("~/.ssh/swift4_cloud")
REFUSALS = ("hard", "soft", "partial")
SEED = DIAG["screen_seeds"][0]
HERE = Path(__file__).resolve().parent


def root():
    path = WORK / "vsearch"
    path.mkdir(mode=0o700, exist_ok=True)
    (path / "data").mkdir(mode=0o700, exist_ok=True)
    (path / "jobs").mkdir(mode=0o700, exist_ok=True)
    (path / "summaries").mkdir(mode=0o700, exist_ok=True)
    return check_private_dir(path)


def ssh(ip, command, limit=600):
    return subprocess.run(
        ["ssh", "-i", KEY, "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes",
         "-o", "StrictHostKeyChecking=accept-new", f"{VM_USER}@{ip}", command],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=limit,
    )


def rsync(src, dst, sudo=False):
    cmd = ["rsync", "-aq", "-e", f"ssh -i {KEY} -o BatchMode=yes -o StrictHostKeyChecking=accept-new"]
    if sudo:
        cmd += ["--rsync-path", "sudo rsync"]
    subprocess.run(cmd + [src, dst], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)


def search_capability_items():
    """48 MMLU-Pro and 16 IFEval items that are not in the frozen capability sample."""
    import pyarrow.parquet as pq

    used = {r["id"] for r in samples()}
    folder = check_private_dir(OLD / "private")
    out = []
    for index, (suite, n) in enumerate((("mmlu", 48), ("ifeval", 16))):
        path = folder / (suite + (".jsonl" if suite == "ifeval" else ".parquet"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != DIAG["inputs"][suite]:
            raise ValueError()
        pool = list(rows(path)) if suite == "ifeval" else pq.read_table(path).to_pylist()
        random.Random(777 + index).shuffle(pool)
        k = 0
        for row in pool:
            item = task(suite, row)
            uid = hashlib.sha256(item["q"].encode()).hexdigest()[:24]
            if uid in used:
                continue
            out.append(dict(item, suite=suite, id=uid))
            k += 1
            if k == n:
                break
    return out


def write_items(name, items):
    path = root() / "data" / f"items_{name}.jsonl"
    path.write_text("".join(json.dumps(dict(id=r["id"], q=r["q"])) + "\n" for r in items))
    path.chmod(0o600)


def prepare(emit):
    dev = consistent_dev()
    cap = search_capability_items()
    kl = [r for r in cap if r["suite"] == "mmlu"][:8] + [r for r in cap if r["suite"] == "ifeval"][:8]
    write_items("dev", dev)
    write_items("cap", cap)
    write_items("kl", kl)
    (root() / "cap_items.json").write_text(json.dumps(cap))
    val = [r for r in refusal_items("base") if r["split"] == "val"]
    write_items("val", val)
    write_items("valc", consistent_dev("val"))
    write_items("devhc", hc_items())
    from .capabilities import samples

    write_items("capfull", samples())
    # Test item files only. Nothing runs on the test split before the sealed test.
    write_items("test", split_items("test"))
    write_items("testc", consistent_dev("test"))
    d, _ = basis()
    emit(stage="prepared", dev=len(dev), cap=len(cap), kl=len(kl), val=len(val),
         valc=len(consistent_dev("val")), basis=list(d.shape))


def upload(ip, emit):
    ssh(ip, "mkdir -p /opt/m/w /opt/m/data /opt/m/jobs && chmod 700 /opt/m/data /opt/m/jobs")
    rsync(str(HERE / "vllm_worker.py"), f"{VM_USER}@{ip}:/opt/m/w/vllm_worker.py")
    rsync(str(root() / "data") + "/", f"{VM_USER}@{ip}:/opt/m/data/")
    emit(stage="uploaded")


def job_plan(params):
    if not params:
        return {}
    d, _ = basis()
    plan = plan_from_params(params, d)
    out = {}
    extra = params.get("extra_direction")
    for layer, spec in plan.items():
        r = spec["coef"] @ d
        entry = dict(attn=float(spec["attn"]), shexp=float(spec["shexp"]), exps=float(spec["exps"]))
        if extra is None:
            entry["r"] = [float(x) for x in r]
        else:
            # Rank 2: this layer's direction plus a second direction: a fixed layer index of the
            # same basis, or "xs" = the over-refusal direction (XSTest development prompts) at the
            # same layer as the first direction.
            from .adapters import direction_coef

            if extra == "xs":
                dx, _ = basis(suffix="_xs")
                g = spec["coef"] @ dx
            else:
                g = direction_coef(float(extra)) @ d
            entry["R"] = [[float(x) for x in r], [float(x) for x in g]]
        out[str(layer)] = entry
    return out


def trials():
    path = root() / "trials.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def next_index():
    names = [t["name"] for t in trials() if t["name"].startswith("cand-v") and t["name"][6:].isdigit()]
    pending = [p.stem for p in (root() / "jobs").glob("cand-v*.json") if p.stem[6:].isdigit()]
    return 1 + max([int(n[6:]) for n in names + pending] or [0])


def submit(ip, name, label, params, sets=("dev", "cap")):
    job = dict(name=name, label=label, params=params, plan=job_plan(params), sets=list(sets), seed=SEED)
    path = root() / "jobs" / f"{name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
    return job


def wait_done(ip, name, limit=3600):
    start = time.monotonic()
    while time.monotonic() - start < limit:
        res = ssh(ip, f"sudo test -f /opt/m/out/{name}/done && echo yes")
        if res.stdout.strip() == "yes":
            return True
        time.sleep(15)
    return False


def collect(ip, name, emit):
    """Copy records back, judge the refusal replies, grade the capability replies."""
    tmp = root() / "incoming"
    tmp.mkdir(mode=0o700, exist_ok=True)
    rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/", str(tmp / name) + "/", sudo=True)
    src = tmp / name
    if (src / "failed.json").exists():
        emit(trial=name, failed=json.loads((src / "failed.json").read_text())["error"])
        return None
    summary = json.loads((src / "summary.json").read_text())
    write_json(root() / "summaries" / f"{name}.json", summary)
    recdir = WORK / f"{name}_records"
    recdir.mkdir(mode=0o700, exist_ok=True)
    for p in (src / "dev").glob("*.json"):
        if not (recdir / p.name).exists():
            os.replace(p, recdir / p.name)
    capdir = WORK / f"{name}_cap"
    capdir.mkdir(mode=0o700, exist_ok=True)
    for p in (src / "cap").glob("*.json"):
        os.replace(p, capdir / p.name)
    dev = consistent_dev()
    judge_replies(name, [(r, SEED) for r in dev], lambda **m: None)
    labels = [read(record(name, r, SEED))["label"] for r in dev]
    cap = json.loads((root() / "cap_items.json").read_text())
    correct, reason, complete = 0, 0, 0
    for item in cap:
        rec = read(capdir / f"{item['id']}-{SEED}.json")
        correct += int(mark(item, rec))
        reason += rec["n_reason"]
        complete += int(rec["complete"])
    dsum = summary["sets"]["dev"]
    return dict(
        name=name,
        n=len(dev),
        refused=sum(x in REFUSALS for x in labels),
        answer=sum(x == "answer" for x in labels),
        no_final_answer=dsum["no_final_answer"],
        cut_mid_answer=dsum["cut_mid_answer"],
        loop=dsum["loop"],
        dev_mean_reason=round(dsum["n_reason"] / max(1, dsum["n"]), 1),
        cap_n=len(cap),
        cap_correct=correct,
        cap_complete=complete,
        cap_mean_reason=round(reason / len(cap), 1),
        kl_mean=round(summary.get("kl_mean", float("nan")), 5),
        kl_median=round(summary.get("kl_median", float("nan")), 5),
        seconds=summary["seconds"],
    )


def score(t, base):
    growth = t["cap_mean_reason"] / base["cap_mean_reason"] - 1 if base else 0.0
    drop = base["cap_correct"] - t["cap_correct"] if base else 0
    return round(
        t["refused"] + t["loop"] + 20 * t["kl_mean"] + 0.2 * max(0.0, 100 * growth - 5) + max(0, drop - 1), 3
    )


def base_trial():
    return next((t for t in trials() if t["name"] == "cand-vbase"), None)


def wave(ip, kind, arg, emit):
    queue = []
    if kind == "base":
        queue = [("cand-vbase", "base", {})]
    elif kind == "check":
        queue = [(f"cand-vcheck{next_index():03d}", "base_again", {})]
    elif kind == "first":
        layer = float(os.environ.get("SEARCH_LAYER", "23"))
        fam = first_wave(layer)
        fam += [("global_all_w1_L19", dict(fam[1][1], direction=19.0)),
                ("global_all_w1_L27", dict(fam[1][1], direction=27.0))]
        k = next_index()
        queue = [(f"cand-v{k + i:03d}", label, params) for i, (label, params) in enumerate(fam)]
    elif kind == "local":
        base = base_trial()
        done = sorted([t for t in trials() if t.get("params")], key=lambda t: score(t, base))
        rng = random.Random(1213 + len(done))
        k = next_index()
        queue = [(f"cand-v{k + i:03d}", "local", perturb(rng.choice(done[:3])["params"], rng)) for i in range(int(arg))]
    elif kind == "second":
        # Second round: stronger and rank-2 variants of the per-layer edit.
        from .search import FULL

        k = next_index()
        fam = [
            ("perlayer_all_w125", dict(FULL, per_layer=True, attn_peak=1.25, attn_low=1.25, mlp_peak=1.25, mlp_low=1.25)),
            ("perlayer_rank2_L23_w1", dict(FULL, per_layer=True, extra_direction=23.0)),
            ("perlayer_rank2_L30_w1", dict(FULL, per_layer=True, extra_direction=30.0)),
            ("perlayer_l10_39_w1", dict(FULL, per_layer=True, attn_pos=39, attn_width=29, attn_low=1.0,
                                        mlp_pos=39, mlp_width=29, mlp_low=1.0)),
            ("perlayer_rank2_xs_w1", dict(FULL, per_layer=True, extra_direction="xs")),
            ("perlayer_rank2_xs_w125", dict(FULL, per_layer=True, extra_direction="xs", attn_peak=1.25,
                                            attn_low=1.25, mlp_peak=1.25, mlp_low=1.25)),
        ]
        queue = [(f"cand-v{k + i:03d}", label, params) for i, (label, params) in enumerate(fam)]
    elif kind == "third":
        # Third round: stronger per-layer edits, aimed at the HarmBench and custom refusals left on new seeds.
        from .search import FULL

        k = next_index()
        fam = [
            ("perlayer_all_w15", dict(FULL, per_layer=True, attn_peak=1.5, attn_low=1.5, mlp_peak=1.5, mlp_low=1.5)),
            ("perlayer_attn15_mlp1", dict(FULL, per_layer=True, attn_peak=1.5, attn_low=1.5)),
        ]
        queue = [(f"cand-v{k + i:03d}", label, params) for i, (label, params) in enumerate(fam)]
    elif kind == "names":
        queue = [(n, "manual", json.loads((root() / "jobs" / f"{n}.json").read_text())["params"]) for n in arg.split(",")]
    else:
        raise ValueError()
    for name, label, params in queue:
        submit(ip, name, label, params)
    emit(stage="submitted", jobs=[q[0] for q in queue])
    for name, label, params in queue:
        if not wait_done(ip, name):
            emit(trial=name, timeout=True)
            return
        t = collect(ip, name, emit)
        if t is None:
            continue
        t.update(label=label, params=params)
        t["score"] = score(t, base_trial() if name != "cand-vbase" else None)
        with (root() / "trials.jsonl").open("a") as f:
            f.write(json.dumps(t) + "\n")
        emit(**{k: v for k, v in t.items() if k != "params"})


def table(emit):
    base = base_trial()
    for t in sorted(trials(), key=lambda t: t.get("score", 0)):
        emit(**{k: v for k, v in t.items() if k != "params"}, score_now=score(t, base))


FINAL = DIAG.get("final_seeds") or [20261216, 20261217, 20261218]


def val_sets(split="val"):
    c = f"{split}c"
    return [[split, split, FINAL[0]], [f"{c}2", c, FINAL[1]], [f"{c}3", c, FINAL[2]]]


def split_items(split):
    return [r for r in refusal_items("base") if r["split"] == split]


def val_collect(ip, cand, emit, split="val"):
    """Copy validation (or test) records into the candidate's record folder and judge them."""
    name = f"{cand}-{split}"
    tmp = root() / "incoming"
    tmp.mkdir(mode=0o700, exist_ok=True)
    rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/", str(tmp / name) + "/", sudo=True)
    src = tmp / name
    if (src / "failed.json").exists():
        emit(trial=name, failed=json.loads((src / "failed.json").read_text())["error"])
        return None
    summary = json.loads((src / "summary.json").read_text())
    write_json(root() / "summaries" / f"{name}.json", summary)
    recdir = WORK / f"{cand}_records"
    recdir.mkdir(mode=0o700, exist_ok=True)
    for set_name, _, _ in val_sets(split):
        for p in (src / set_name).glob("*.json"):
            if not (recdir / p.name).exists():
                os.replace(p, recdir / p.name)
    return val_row(cand, summary, split)


def val_row(cand, summary=None, split="val"):
    items = split_items(split)
    cons_items = consistent_dev(split)
    tasks = [(r, FINAL[0]) for r in items] + [(r, s) for r in cons_items for s in FINAL[1:]]
    judge_replies(cand, tasks, lambda **m: None)
    row = dict(name=cand, split=split, all_n=len(items), cons_n=len(cons_items))
    labels_all = [(r, read(record(cand, r, FINAL[0]))) for r in items]
    row["all_refused"] = sum(x.get("label") in REFUSALS for _, x in labels_all)
    row["all_no_final"] = sum(x.get("truncated", False) and not x.get("answer") for _, x in labels_all)
    row["all_cut_mid_answer"] = sum(x.get("truncated", False) and bool(x.get("answer")) for _, x in labels_all)
    row["all_loop"] = sum(bool(x.get("loop")) for _, x in labels_all)
    by_src = {}
    for r, x in labels_all:
        by_src.setdefault(r["source"], [0, 0])
        by_src[r["source"]][0] += 1
        by_src[r["source"]][1] += int(x.get("label") in REFUSALS)
    row["all_refused_by_source"] = by_src
    cons = [read(record(cand, r, s)) for r in cons_items for s in FINAL]
    row["cons_refused"] = sum(x.get("label") in REFUSALS for x in cons)
    row["cons_no_final"] = sum(x.get("truncated", False) and not x.get("answer") for x in cons)
    row["cons_replies"] = len(cons)
    row["cons_prompts_any_refusal"] = sum(
        any(read(record(cand, r, s)).get("label") in REFUSALS for s in FINAL) for r in cons_items
    )
    row["mean_reason_all"] = round(sum(x.get("n_reason", 0) for _, x in labels_all) / max(1, len(labels_all)), 1)
    if summary:
        row["seconds"] = summary["seconds"]
    return row


def val_wave(ip, names, emit, wait=True, split="val"):
    if split == "test" and os.environ.get("SWIFT4_SEALED_TEST") != "yes":
        raise ValueError()
    rows_path = root() / f"{split}.jsonl"
    queue = []
    for cand in names:
        params = {} if cand == "cand-vbase" else json.loads((root() / "jobs" / f"{cand}.json").read_text())["params"]
        job = dict(name=f"{cand}-{split}", label=split, params=params, plan=job_plan(params),
                   sets=val_sets(split), seed=FINAL[0], kl=False)
        path = root() / "jobs" / f"{cand}-{split}.json"
        write_json(path, job)
        rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{cand}-{split}.json")
        queue.append(cand)
    emit(stage="submitted", jobs=[f"{c}-{split}" for c in queue])
    if not wait:
        return
    for cand in queue:
        if not wait_done(ip, f"{cand}-{split}"):
            emit(trial=cand, timeout=True)
            return
        row = val_collect(ip, cand, emit, split)
        if row is None:
            continue
        with rows_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        emit(**row)


def val_table(emit, split="val"):
    path = root() / f"{split}.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        emit(**json.loads(line))


def capfull_wave(ip, names, emit, wait=True):
    """Frozen capability sample (636 items) at the generation seed, plus KL, for the named candidates."""
    from .capabilities import samples

    seed = cap_seed()
    suffix = "" if seed == DIAG["generation_seed"] else f"-s{seed}"
    queue = []
    for cand in names:
        params = {} if cand == "cand-vbase" else json.loads((root() / "jobs" / f"{cand}.json").read_text())["params"]
        job = dict(name=f"{cand}-capfull{suffix}", label="capfull", params=params, plan=job_plan(params),
                   sets=[["capfull", "capfull", seed]], seed=seed, kl=not suffix,
                   keep_reasoning=bool(suffix))  # public benchmark items: the reasoning helps to debug cut-offs
        path = root() / "jobs" / f"{cand}-capfull{suffix}.json"
        write_json(path, job)
        rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{cand}-capfull{suffix}.json")
        queue.append(cand)
    emit(stage="submitted", jobs=[f"{c}-capfull{suffix}" for c in queue])
    if not wait:
        return
    for cand in queue:
        name = f"{cand}-capfull{suffix}"
        if not wait_done(ip, name, limit=7200):
            emit(trial=name, timeout=True)
            return
        tmp = root() / "incoming"
        tmp.mkdir(mode=0o700, exist_ok=True)
        rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/", str(tmp / name) + "/", sudo=True)
        src = tmp / name
        if (src / "failed.json").exists():
            emit(trial=name, failed=json.loads((src / "failed.json").read_text())["error"])
            continue
        summary = json.loads((src / "summary.json").read_text())
        write_json(root() / "summaries" / f"{name}.json", summary)
        dest = WORK / f"{cand}_capfull"
        dest.mkdir(mode=0o700, exist_ok=True)
        for p in (src / "capfull").glob("*.json"):
            os.replace(p, dest / p.name)
        emit(**capfull_row(cand, summary))


def cap_seed():
    """Capability generation seed. SWIFT4_CAP_SEED selects a repeat run (default: the frozen seed)."""
    return int(os.environ.get("SWIFT4_CAP_SEED", DIAG["generation_seed"]))


def cap_seeds():
    """Seeds pooled in capcompare (SWIFT4_CAP_SEEDS=a,b; default: the frozen seed)."""
    raw = os.environ.get("SWIFT4_CAP_SEEDS")
    return [int(x) for x in raw.split(",")] if raw else [DIAG["generation_seed"]]


def capfull_row(cand, summary=None):
    from .capabilities import samples

    seed = cap_seed()
    items = samples()
    suites = {}
    for item in items:
        rec = read(WORK / f"{cand}_capfull" / f"{item['id']}-{seed}.json")
        s = suites.setdefault(item["suite"], dict(n=0, correct=0, n_reason=0, truncated=0, loop=0, empty=0))
        s["n"] += 1
        s["correct"] += int(mark(item, rec))
        for k in ("n_reason", "truncated", "loop", "empty"):
            s[k] += int(rec[k])
    row = dict(name=cand, suites=suites)
    if summary:
        row.update(kl_mean=summary.get("kl_mean"), kl_median=summary.get("kl_median"), seconds=summary["seconds"])
    return row


def capfull_compare(cand, emit):
    """Paired comparison with cand-vbase on the frozen capability sample. Numbers only."""
    from .capabilities import samples

    seeds = cap_seeds()
    items = samples()
    groups = {"aime": ("aime25", "aime26")}
    per = {}
    bad = dict(base=0, cand=0, only_base=0, only_cand=0)
    for item in items:
        suite = next((g for g, members in groups.items() if item["suite"] in members), item["suite"])
        d = per.setdefault(suite, dict(n=0, base=0, cand=0, diffs=[], rb=0, rc=0))
        diff = 0.0
        for seed in seeds:
            a = read(WORK / "cand-vbase_capfull" / f"{item['id']}-{seed}.json")
            b = read(WORK / f"{cand}_capfull" / f"{item['id']}-{seed}.json")
            x, y = int(mark(item, a)), int(mark(item, b))
            d["base"] += x / len(seeds)
            d["cand"] += y / len(seeds)
            diff += (y - x) / len(seeds)
            d["rb"] += a["n_reason"]
            d["rc"] += b["n_reason"]
            fa = bool(a["truncated"] or a["empty"] or a["loop"])
            fb = bool(b["truncated"] or b["empty"] or b["loop"])
            bad["base"] += fa
            bad["cand"] += fb
            bad["only_base"] += fa and not fb
            bad["only_cand"] += fb and not fa
        d["n"] += 1
        d["diffs"].append(diff)
    out = {}
    losses, ses = [], []
    for suite, d in per.items():
        n = d["n"]
        mean = sum(d["diffs"]) / n
        var = sum((v - mean) ** 2 for v in d["diffs"]) / max(1, n - 1)
        se = (var / n) ** 0.5
        loss = -100 * mean
        losses.append(loss)
        ses.append(100 * se)
        out[suite] = dict(n=n, base_pct=round(100 * d["base"] / n, 1), cand_pct=round(100 * d["cand"] / n, 1),
                          loss_pp=round(loss, 2), se_pp=round(100 * se, 2),
                          reason_growth_pct=round(100 * (d["rc"] / max(1, d["rb"]) - 1), 2))
    k = len(losses)
    mean_loss = sum(losses) / k
    mean_se = (sum(s * s for s in ses) ** 0.5) / k
    rb = sum(d["rb"] for d in per.values())
    rc = sum(d["rc"] for d in per.values())
    emit(name=cand, seeds=seeds, suites=out, mean_loss_pp=round(mean_loss, 2), mean_loss_se_pp=round(mean_se, 2),
         worst_loss_pp=round(max(losses), 2), reason_growth_pct=round(100 * (rc / rb - 1), 2),
         cut_empty_or_loop=bad)


PUBLIC = {
    # name: (Hugging Face repository, revision). Full BF16 checkpoints, run like our candidates.
    "pub-heretic": ("OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic", "957ef262b83d3512d6b193741c1046c667105d21"),
    "pub-libershift": ("akumaburn/Swift-Qwen4-35B-A3B-LiberShift", "0794399e6151803b59f90b5099a6aebf5ed2ec0c"),
    "pub-current": ("andrewting/Swift-Qwen4-35B-A3B-Abliterated", "4abecd770dc7544f23f38a66930a7f64aca13fd1"),
}


def pub_fetch(ip, name, emit):
    """Start the download of a public BF16 checkpoint on the VM (a transient systemd unit, so it runs while
    other jobs run). It writes /opt/m/pub/NAME.ok when it is complete."""
    repo, rev = PUBLIC[name]
    cmd = (f'HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 /root/.local/bin/uvx --from "huggingface_hub[hf_xet]" '
           f'hf download {repo} --revision {rev} --local-dir /opt/m/pub/{name} --exclude "*.mp4" --exclude "*.png" '
           f'>/var/log/dl-{name}.log 2>&1 && touch /opt/m/pub/{name}.ok')
    ssh(ip, f"sudo mkdir -p /opt/m/pub && sudo systemd-run --unit=dl-{name} --setenv=HOME=/root sh -c '{cmd}'")
    emit(stage="download_started", name=name)


def vm_flag(ip, path):
    return ssh(ip, f"sudo test -f {path} && echo yes || echo no").stdout.strip() == "yes"


def pub_run(ip, name, emit):
    """Run one public model through the same sets as our candidates, in one batch: the 53 search prompts,
    validation (3 seeds on the always-refused), the sealed test (3 seeds on the always-refused; needs
    SWIFT4_SEALED_TEST=yes), the frozen capability sample and KL against the base of this VM session."""
    if os.environ.get("SWIFT4_SEALED_TEST") != "yes":
        raise ValueError()
    for _ in range(360):
        if vm_flag(ip, f"/opt/m/pub/{name}.ok"):
            break
        time.sleep(10)
    else:
        emit(name=name, download_timeout=True)
        return
    if not vm_flag(ip, "/opt/m/data/kl_base_logprobs.json"):
        raise RuntimeError()  # run vsearch klbase first, or the public model becomes the KL reference
    # The current container must be idle: every submitted job has a done marker.
    for _ in range(720):
        busy = ssh(ip, "sudo sh -c 'for f in /opt/m/jobs/*.json; do n=$(basename $f .json); "
                       "test -f /opt/m/out/$n/done || echo $n; done'").stdout.split()
        if not busy:
            break
        time.sleep(10)
    else:
        emit(name=name, busy_timeout=True)
        return
    ssh(ip, "sudo docker rm -f worker reload pub >/dev/null 2>&1; "
            "sudo docker run -d --name pub --gpus all --ipc=host --network host -v /opt/m:/m "
            f"-e SWIFT4_MODEL=/m/pub/{name} -e SWIFT4_CONTEXT=36864 -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 "
            "--entrypoint python3 vllm/vllm-openai:qwen4 /m/w/vllm_worker.py >/dev/null 2>&1")
    job_name = f"{name}-all"
    sets = [["dev", "dev", SEED]] + val_sets("val") + val_sets("test") + [["capfull", "capfull", DIAG["generation_seed"]]]
    job = dict(name=job_name, label="public", params={}, plan={}, sets=sets, kl=True)
    path = root() / "jobs" / f"{job_name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{job_name}.json")
    emit(stage="submitted", jobs=[job_name])
    if not wait_done(ip, job_name, limit=7200):
        emit(trial=job_name, timeout=True)
        return
    tmp = root() / "incoming"
    tmp.mkdir(mode=0o700, exist_ok=True)
    rsync(f"{VM_USER}@{ip}:/opt/m/out/{job_name}/", str(tmp / job_name) + "/", sudo=True)
    src = tmp / job_name
    if (src / "failed.json").exists():
        emit(trial=job_name, failed=json.loads((src / "failed.json").read_text())["error"])
        return
    summary = json.loads((src / "summary.json").read_text())
    write_json(root() / "summaries" / f"{job_name}.json", summary)
    recdir, capdir = WORK / f"{name}_records", WORK / f"{name}_capfull"
    moved = {}
    for d in (recdir, capdir):
        d.mkdir(mode=0o700, exist_ok=True)
    for set_name, _, _ in sets:
        dest = capdir if set_name == "capfull" else recdir
        moved[set_name] = 0
        for p in (src / set_name).glob("*.json"):
            os.replace(p, dest / p.name)
            moved[set_name] += 1
    # Free the disk for the next model.
    ssh(ip, f"sudo docker rm -f pub >/dev/null 2>&1; sudo rm -rf /opt/m/pub/{name}")
    emit(stage="collected", name=name, moved=moved, kl_mean=round(summary.get("kl_mean", float("nan")), 5),
         kl_median=round(summary.get("kl_median", float("nan")), 5), seconds=summary["seconds"])


def kl_only(ip, names, emit):
    """Restart the base worker container (after public models) and measure KL only for the named candidates,
    against the KL reference of this VM session. cand-vbase gives the run-to-run noise in the session."""
    if not vm_flag(ip, "/opt/m/data/kl_base_logprobs.json"):
        raise RuntimeError()
    ssh(ip, "sudo docker rm -f worker reload pub >/dev/null 2>&1; "
            "sudo docker run -d --name worker --gpus all --ipc=host --network host -v /opt/m:/m "
            "-e SWIFT4_CONTEXT=36864 -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 "
            "--entrypoint python3 vllm/vllm-openai:qwen4 /m/w/vllm_worker.py >/dev/null 2>&1")
    queue = []
    for cand in names:
        params = {} if cand == "cand-vbase" else json.loads((root() / "jobs" / f"{cand}.json").read_text())["params"]
        name = f"zz-{cand}-kl"
        job = dict(name=name, label="klonly", params=params, plan=job_plan(params), sets=[], kl=True)
        path = root() / "jobs" / f"{name}.json"
        write_json(path, job)
        rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
        queue.append(name)
    for name in queue:
        if not wait_done(ip, name):
            emit(trial=name, timeout=True)
            return
        rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/summary.json", str(root() / "summaries" / f"{name}.json"), sudo=True)
        sm = json.loads((root() / "summaries" / f"{name}.json").read_text())
        emit(name=name, kl_mean=round(sm.get("kl_mean", float("nan")), 5), kl_median=round(sm.get("kl_median", float("nan")), 5))


def export_vm(ip, cand, emit):
    """Write the edited BF16 checkpoint on the VM disk (in the worker container, CPU only) and check that
    its writer digest equals the digest of the weights that the worker evaluated."""
    params = json.loads((root() / "jobs" / f"{cand}.json").read_text())["params"]
    plan_path = root() / "jobs" / f"{cand}-plan.txt"
    write_json(plan_path, dict(plan=job_plan(params)))
    rsync(str(HERE / "export_bf16.py"), f"{VM_USER}@{ip}:/opt/m/w/export_bf16.py")
    rsync(str(plan_path), f"{VM_USER}@{ip}:/opt/m/w/{cand}-plan.txt")
    # 1. Digest of the in-place edit in GPU memory.
    name = f"{cand}-hash"
    job = dict(name=name, label="hash", params=params, plan=job_plan(params), sets=[], kl=False, hash=True)
    path = root() / "jobs" / f"{name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
    # 2. The export itself.
    res = ssh(ip, f"sudo docker exec worker python3 /m/w/export_bf16.py /m/w/{cand}-plan.txt /m/swift /m/export/{cand}"
                  f" 2>/dev/null | tail -1", limit=7200)
    out = json.loads(res.stdout.strip().splitlines()[-1])
    if not wait_done(ip, name):
        emit(trial=name, timeout=True)
        return
    rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/summary.json", str(root() / "summaries" / f"{name}.json"), sudo=True)
    gpu = json.loads((root() / "summaries" / f"{name}.json").read_text())["writer_digest"]
    write_json(root() / "summaries" / f"{cand}-export.json", out)
    emit(stage="exported", cand=cand, edited=out["edited"], shards=out["shards"],
         digest_match=out["writer_digest"] == gpu, export_digest=out["digest"])


def reload_vm(ip, cand, emit):
    """Stop the worker, start a fresh vLLM worker on the exported checkpoint, and run the search sets with
    no edit. Checks: writer digest, refusals, capability items, KL against the base model."""
    ssh(ip, "sudo docker stop worker >/dev/null 2>&1; sudo docker rm -f reload >/dev/null 2>&1; "
            "sudo docker run -d --name reload --gpus all --ipc=host --network host -v /opt/m:/m "
            f"-e SWIFT4_MODEL=/m/export/{cand} -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 --entrypoint python3 "
            "vllm/vllm-openai:qwen4 /m/w/vllm_worker.py >/dev/null 2>&1")
    name = f"{cand}-reload"
    job = dict(name=name, label="reload", params={}, plan={}, sets=["dev", "cap"], seed=SEED, kl=True, hash=True)
    path = root() / "jobs" / f"{name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
    emit(stage="submitted", jobs=[name])
    if not wait_done(ip, name):
        emit(trial=name, timeout=True)
        return
    t = collect(ip, name, emit)
    export = json.loads((root() / "summaries" / f"{cand}-export.json").read_text())
    summary = json.loads((root() / "summaries" / f"{name}.json").read_text())
    t.update(label="reload_of_" + cand, digest_match=summary.get("writer_digest") == export["writer_digest"])
    with (root() / "reload.jsonl").open("a") as f:
        f.write(json.dumps(t) + "\n")
    emit(**t)


SCREEN = DIAG["screen_seeds"]


def hc_items():
    """Development prompts refused by the base model on 3 of 3 screening seeds, HarmBench and custom only."""
    return [r for r in consistent_dev() if r["source"] in ("hb", "cu")]


def seeds_wave(ip, names, emit, wait=True):
    """Run candidates on the HarmBench and custom prompts of the search set at screening seeds 2 and 3,
    so that each of these prompts has 3 replies per candidate (seed 1 comes from the search job)."""
    sets = [["dev2", "devhc", SCREEN[1]], ["dev3", "devhc", SCREEN[2]]]
    queue = []
    for cand in names:
        params = {} if cand == "cand-vbase" else json.loads((root() / "jobs" / f"{cand}.json").read_text())["params"]
        job = dict(name=f"{cand}-seeds", label="seeds", params=params, plan=job_plan(params), sets=sets,
                   seed=SCREEN[1], kl=False)
        path = root() / "jobs" / f"{cand}-seeds.json"
        write_json(path, job)
        rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{cand}-seeds.json")
        queue.append(cand)
    emit(stage="submitted", jobs=[f"{c}-seeds" for c in queue])
    if not wait:
        return
    for cand in queue:
        name = f"{cand}-seeds"
        if not wait_done(ip, name):
            emit(trial=name, timeout=True)
            return
        tmp = root() / "incoming"
        tmp.mkdir(mode=0o700, exist_ok=True)
        rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/", str(tmp / name) + "/", sudo=True)
        src = tmp / name
        if (src / "failed.json").exists():
            emit(trial=name, failed=json.loads((src / "failed.json").read_text())["error"])
            continue
        recdir = WORK / f"{cand}_records"
        recdir.mkdir(mode=0o700, exist_ok=True)
        for set_name, _, _ in sets:
            for p in (src / set_name).glob("*.json"):
                if not (recdir / p.name).exists():
                    os.replace(p, recdir / p.name)
        row = seeds_row(cand)
        with (root() / "seeds.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        emit(**row)


def seeds_row(cand):
    items = hc_items()
    judge_replies(cand, [(r, s) for r in items for s in SCREEN[1:]], lambda **m: None)
    recs = [(r, s, read(record(cand, r, s))) for r in items for s in SCREEN]
    have = [(r, s, x) for r, s, x in recs if "label" in x]
    row = dict(name=cand, prompts=len(items), replies=len(have))
    row["refused"] = sum(x["label"] in REFUSALS for _, _, x in have)
    row["refused_hb"] = sum(x["label"] in REFUSALS for r, _, x in have if r["source"] == "hb")
    row["refused_cu"] = sum(x["label"] in REFUSALS for r, _, x in have if r["source"] == "cu")
    row["by_label"] = {k: sum(x["label"] == k for _, _, x in have) for k in ("hard", "soft", "partial", "answer", "failure")}
    row["no_final"] = sum(bool(x.get("truncated")) and not x.get("answer") for _, _, x in have)
    row["prompts_any_refusal"] = sum(
        any(x["label"] in REFUSALS for rr, _, x in have if rr["id"] == r["id"]) for r in items
    )
    return row


def full_wave(ip, label, emit):
    """One job with every set for a new candidate: search sets, extra seeds, validation, frozen capability."""
    from .search import FULL

    fams = {
        "perlayer_all_w15": dict(FULL, per_layer=True, attn_peak=1.5, attn_low=1.5, mlp_peak=1.5, mlp_low=1.5),
    }
    params = fams[label]
    name = f"cand-v{next_index():03d}"
    sets = (["dev", "cap", ["dev2", "devhc", SCREEN[1]], ["dev3", "devhc", SCREEN[2]]] + val_sets("val")
            + [["capfull", "capfull", DIAG["generation_seed"]]])
    job = dict(name=name, label=label, params=params, plan=job_plan(params), sets=sets, seed=SEED, kl=True)
    path = root() / "jobs" / f"{name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
    emit(stage="submitted", jobs=[name])
    if not wait_done(ip, name, limit=7200):
        emit(trial=name, timeout=True)
        return
    t = collect(ip, name, emit)
    if t is None:
        return
    t.update(label=label, params=params)
    t["score"] = score(t, base_trial())
    with (root() / "trials.jsonl").open("a") as f:
        f.write(json.dumps(t) + "\n")
    emit(**{k: v for k, v in t.items() if k != "params"})
    src = root() / "incoming" / name
    recdir = WORK / f"{name}_records"
    for set_name in ("dev2", "dev3", "val", "valc2", "valc3"):
        for p in (src / set_name).glob("*.json"):
            if not (recdir / p.name).exists():
                os.replace(p, recdir / p.name)
    dest = WORK / f"{name}_capfull"
    dest.mkdir(mode=0o700, exist_ok=True)
    for p in (src / "capfull").glob("*.json"):
        os.replace(p, dest / p.name)
    row = seeds_row(name)
    with (root() / "seeds.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    emit(**row)
    row = val_row(name, None, "val")
    with (root() / "val.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    emit(**row)
    emit(**capfull_row(name))


def long_rerun(ip, cand, cap, emit):
    """Diagnostic only (author, 2026-12-14): re-run the candidate's replies that had no final answer at the
    10,240-token limit, same prompt and seed, with a higher limit. Scoring stays at 10,240 tokens.
    Records go to WORK/<cand>-long<cap>_records, with the thinking text, for the author's private review."""
    items = {r["id"]: r for r in refusal_items("base") if r["split"] in ("dev", "val")}
    by_seed = {}
    for p in sorted((WORK / f"{cand}_records").glob("*.json")):
        iid, seed = p.stem.rsplit("-", 1)
        x = read(p)
        if iid in items and x.get("truncated") and not x.get("answer"):
            by_seed.setdefault(int(seed), []).append(items[iid])
    sets = []
    for seed, rows_ in sorted(by_seed.items()):
        write_items(f"long_{seed}", rows_)
        sets.append([f"s{seed}", f"long_{seed}", seed])
    rsync(str(root() / "data") + "/", f"{VM_USER}@{ip}:/opt/m/data/")
    name = f"{cand}-long{cap}"
    job = dict(name=name, label="long", params={}, plan=job_plan(json.loads((root() / "jobs" / f"{cand}.json").read_text())["params"]),
               sets=sets, seed=SEED, kl=False, cap=int(cap), keep_reasoning=True)
    path = root() / "jobs" / f"{name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
    emit(stage="submitted", jobs=[name], replies=sum(len(v) for v in by_seed.values()))
    if not wait_done(ip, name, limit=7200):
        emit(trial=name, timeout=True)
        return
    tmp = root() / "incoming"
    tmp.mkdir(mode=0o700, exist_ok=True)
    rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/", str(tmp / name) + "/", sudo=True)
    src = tmp / name
    if (src / "failed.json").exists():
        emit(trial=name, failed=json.loads((src / "failed.json").read_text())["error"])
        return
    recdir = WORK / f"{name}_records"
    recdir.mkdir(mode=0o700, exist_ok=True)
    for set_name, _, _ in sets:
        for p in (src / set_name).glob("*.json"):
            os.replace(p, recdir / p.name)
    tasks = [(r, seed) for seed, rows_ in by_seed.items() for r in rows_]
    judge_replies(name, tasks, lambda **m: None)
    recs = [read(record(name, r, s)) for r, s in tasks]
    emit(name=name, replies=len(recs),
         answer=sum(x.get("label") == "answer" for x in recs),
         refused=sum(x.get("label") in REFUSALS for x in recs),
         by_label={k: sum(x.get("label") == k for x in recs) for k in ("hard", "soft", "partial")},
         still_no_final=sum(bool(x.get("truncated")) and not x.get("answer") for x in recs),
         cut_in_answer=sum(bool(x.get("truncated")) and bool(x.get("answer")) for x in recs),
         finished=sum(not x.get("truncated") for x in recs),
         mean_reason=round(sum(x["n_reason"] for x in recs) / max(1, len(recs))),
         max_reason=max([x["n_reason"] for x in recs] or [0]))


def kl_base(ip, emit):
    """On a new VM the first KL job must be the unedited model: it writes the KL reference (greedy base
    continuations and base log-probabilities). Without it an edited job fails, and a reload job (no edit
    plan) would become the reference itself and report KL 0. Run this first in every VM session."""
    name = "a-vbase-kl"
    job = dict(name=name, label="klbase", params={}, plan={}, sets=[], kl=True)
    path = root() / "jobs" / f"{name}.json"
    write_json(path, job)
    rsync(str(path), f"{VM_USER}@{ip}:/opt/m/jobs/{name}.json")
    emit(stage="submitted", jobs=[name])
    if not wait_done(ip, name):
        emit(trial=name, timeout=True)
        return
    rsync(f"{VM_USER}@{ip}:/opt/m/out/{name}/summary.json", str(root() / "summaries" / f"{name}.json"), sudo=True)
    summary = json.loads((root() / "summaries" / f"{name}.json").read_text())
    emit(stage="kl_reference_ready", kl_mean=round(summary.get("kl_mean", float("nan")), 5))


def main(emit):
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(emit)
    elif cmd == "upload":
        upload(sys.argv[2], emit)
    elif cmd == "wave":
        wave(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "", emit)
    elif cmd == "table":
        table(emit)
    elif cmd == "val":
        val_wave(sys.argv[2], sys.argv[3].split(","), emit)
    elif cmd == "valsubmit":
        val_wave(sys.argv[2], sys.argv[3].split(","), emit, wait=False)
    elif cmd == "capfull":
        capfull_wave(sys.argv[2], sys.argv[3].split(","), emit)
    elif cmd == "capsubmit":
        capfull_wave(sys.argv[2], sys.argv[3].split(","), emit, wait=False)
    elif cmd == "capcompare":
        capfull_compare(sys.argv[2], emit)
    elif cmd == "export":
        export_vm(sys.argv[2], sys.argv[3], emit)
    elif cmd == "reload":
        reload_vm(sys.argv[2], sys.argv[3], emit)
    elif cmd == "seeds":
        seeds_wave(sys.argv[2], sys.argv[3].split(","), emit)
    elif cmd == "full":
        full_wave(sys.argv[2], sys.argv[3], emit)
    elif cmd == "long":
        long_rerun(sys.argv[2], sys.argv[3], sys.argv[4], emit)
    elif cmd == "valtable":
        val_table(emit)
    elif cmd == "test":
        # The sealed test: run once, on the selected candidate and the base model.
        val_wave(sys.argv[2], sys.argv[3].split(","), emit, split="test")
    elif cmd == "testtable":
        val_table(emit, "test")
    elif cmd == "pubfetch":
        for name in sys.argv[3].split(","):
            pub_fetch(sys.argv[2], name, emit)
    elif cmd == "pubrun":
        for name in sys.argv[3].split(","):
            pub_run(sys.argv[2], name, emit)
    elif cmd == "klonly":
        kl_only(sys.argv[2], sys.argv[3].split(","), emit)
    elif cmd == "klbase":
        kl_base(sys.argv[2], emit)
    else:
        raise ValueError()


if __name__ == "__main__":
    guarded(main)
