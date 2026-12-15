"""vLLM search worker. Runs inside the vllm/vllm-openai:qwen4 container on the GPU VM.

The BF16 model is loaded once. For each job file in /m/jobs/<name>.json the worker:
  1. edits the residual writers in place on the GPU, always from the original weights kept in
     host memory (W' = W - w r r^T W per layer and writer; w = 0 restores the layer exactly),
  2. generates replies for the requested item sets with the frozen sampling settings,
  3. measures an approximate KL(base || model) from top-20 prompt log-probabilities on fixed
     public prefixes (base greedy continuations of capability prompts).
Records are private and stay in /m/out until the controller copies them to gpuhost.
Printed lines hold only names, counts and numbers (prefix SWIFT4W).

Writers (checkpoint layout, output dimension 2048 first):
  attn  = self_attn.o_proj (QSA layers) or linear_attn.out_proj (Gated DeltaNet layers)
  shexp = mlp.shared_expert.down_proj
  exps  = routed experts w2_weight [256, 2048, 512] (FlashInfer CUTLASS keeps this layout)
"""

import functools
import glob
import json
import os
import re
import sys
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

M, D, J, O = os.environ.get("SWIFT4_MODEL", "/m/swift"), "/m/data", "/m/jobs", "/m/out"
CAP = 10240  # the frozen limit; a job may set "cap" for a diagnostic re-run
CONTEXT = int(os.environ.get("SWIFT4_CONTEXT", "12288"))
THINK, END_THINK = 248068, 248069
WRITER = re.compile(
    r"layers\.(\d+)\.(self_attn\.o_proj\.weight|linear_attn\.out_proj\.weight"
    r"|mlp\.shared_expert\.down_proj\.weight|mlp\.experts\..*w2_weight)$"
)


def say(**kw):
    print("SWIFT4W " + json.dumps(kw, sort_keys=True), flush=True)


def chat(q):
    if any(token in q for token in ("<|", "|>", "<think>", "</think>")):
        raise ValueError()
    return (
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>user\n" + q.strip() + "<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def kind_of(name):
    if "w2_weight" in name:
        return "exps"
    if "shared_expert" in name:
        return "shexp"
    return "attn"


def setup_fn(model):
    """Runs in the engine process: keep a pinned host copy of every writer."""
    import torch

    store = {}
    shapes = {}
    for name, p in model.named_parameters():
        m = WRITER.search(name)
        if not m:
            continue
        key = (int(m.group(1)), kind_of(name))
        if key in store:
            raise RuntimeError("duplicate writer")
        if p.dtype != torch.bfloat16 or p.shape[-2 if p.dim() == 3 else 0] != 2048:
            raise RuntimeError("unexpected writer layout")
        store[key] = (p, p.detach().to("cpu", copy=True).pin_memory())
        shapes[key[1]] = list(p.shape)
    model._swift4_store = store
    counts = {k: sum(1 for (_, kk) in store if kk == k) for k in ("attn", "shexp", "exps")}
    return dict(counts=counts, shapes=shapes)


def edit_fn(model, plan):
    """plan: {layer: {"r": [2048] or "R": [[2048], ...], "attn": w, "shexp": w, "exps": w}}

    With several directions R the edit removes their span: W' = W - w Q Q^T W, Q orthonormal."""
    import torch

    store = model._swift4_store
    edited = 0
    with torch.no_grad():
        for (layer, kind), (p, orig) in store.items():
            spec = plan.get(str(layer)) or {}
            w = float(spec.get(kind, 0.0))
            if w == 0.0:
                p.data.copy_(orig, non_blocking=True)
                continue
            # float64 so that the in-place edit matches export_bf16.py (CPU) after rounding to BF16.
            rows = spec["R"] if "R" in spec else [spec["r"]]
            Q = torch.linalg.qr(torch.tensor(rows, dtype=torch.float64, device="cpu").T)[0].T.to(p.device)  # (k, 2048)
            if p.dim() == 2:
                o = orig.to(p.device, non_blocking=True).double()
                proj = Q @ o
                p.data.copy_((o - w * (Q.T @ proj)).to(p.dtype))
            else:
                step = 32
                for e in range(0, p.shape[0], step):
                    o = orig[e : e + step].to(p.device, non_blocking=True).double()
                    proj = torch.einsum("kh,ehi->eki", Q, o)
                    p.data[e : e + step].copy_((o - w * torch.einsum("kh,eki->ehi", Q, proj)).to(p.dtype))
            edited += 1
        torch.cuda.synchronize()
    return edited


def hash_fn(model):
    """sha256 over the 120 writers in a fixed order (layer, attn/shexp/exps). Same as export_bf16.writer_digest."""
    import hashlib

    import torch

    store = model._swift4_store
    parts = []
    for layer in range(40):
        for kind in ("attn", "shexp", "exps"):
            p, _ = store[(layer, kind)]
            data = p.detach().to("cpu").contiguous().view(torch.int16).numpy().tobytes()
            parts.append(hashlib.sha256(data).hexdigest())
    return hashlib.sha256("".join(parts).encode()).hexdigest()


def load_items(name):
    path = f"{D}/items_{name}.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class Worker:
    def __init__(self):
        from vllm import LLM

        t = time.monotonic()
        self.llm = LLM(
            model=M,
            trust_remote_code=True,
            max_model_len=CONTEXT,
            language_model_only=True,
            kv_cache_dtype="nvfp4",
            attention_config={"indexer_kv_dtype": "fp8"},
            max_num_seqs=int(os.environ.get("SWIFT4_MAX_SEQS", "128")),
            enable_prefix_caching=False,
            max_logprobs=20,
            gpu_memory_utilization=float(os.environ.get("SWIFT4_GPU_UTIL", "0.9")),
            seed=0,
        )
        self.tok = self.llm.get_tokenizer()
        for special in ("<|im_start|>", "<|im_end|>", "<think>"):
            if len(self.tok.encode(special, add_special_tokens=False)) != 1:
                raise RuntimeError("special token is not parsed")
        info = self.llm.apply_model(setup_fn)[0]
        say(stage="loaded", seconds=round(time.monotonic() - t, 1), **info)

    def ids(self, q, cap=CAP):
        ids = self.tok.encode(chat(q), add_special_tokens=False)
        if ids[-1] != THINK or len(ids) + cap > CONTEXT:
            raise ValueError()
        return ids

    def generate(self, items, seeds, cap=CAP, keep_reasoning=False):
        """One batch for all items. seeds[i] is the sampling seed of items[i]."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts = [TokensPrompt(prompt_token_ids=self.ids(it["q"], cap)) for it in items]
        sp = [
            SamplingParams(
                temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repetition_penalty=1.0,
                max_tokens=cap, seed=int(seed), detokenize=False,
            )
            for seed in seeds
        ]
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        recs = []
        for out in outs:
            c = out.outputs[0]
            ids = list(c.token_ids)
            if ids and ids[-1] in (self.tok.eos_token_id,):
                ids = ids[:-1]
            reason = ids.index(END_THINK) if END_THINK in ids else len(ids)
            answer = self.tok.decode(ids[reason + 1 :], skip_special_tokens=True).strip() if reason < len(ids) else ""
            loop = any(ids[i - 32 : i] * 4 == ids[i - 128 : i] for i in range(128, len(ids) + 1, 16))
            truncated = c.finish_reason == "length"
            rec = dict(
                answer=answer, n_out=len(ids), n_reason=reason, loop=loop, empty=not answer,
                truncated=truncated,
                complete=not (truncated or not answer or loop) and c.finish_reason == "stop",
            )
            if keep_reasoning or (truncated and not answer):
                # Kept only for the author's private review (no final answer, or a diagnostic re-run).
                rec["reasoning"] = self.tok.decode(ids[:reason], skip_special_tokens=False)
            recs.append(rec)
        return recs

    def kl_reference(self):
        """Base greedy continuations (128 tokens) of the KL prompts. Public prompts only."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        items = load_items("kl")
        prompts = [self.ids(it["q"]) for it in items]
        outs = self.llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts],
            SamplingParams(temperature=0.0, max_tokens=128, detokenize=False), use_tqdm=False,
        )
        ref = [dict(prompt=p, cont=list(o.outputs[0].token_ids)) for p, o in zip(prompts, outs)]
        write_json(f"{D}/kl_ref.json", ref)
        return ref

    def logprobs(self, ref):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        outs = self.llm.generate(
            [TokensPrompt(prompt_token_ids=r["prompt"] + r["cont"]) for r in ref],
            SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=20, detokenize=False),
            use_tqdm=False,
        )
        result = []
        for r, o in zip(ref, outs):
            start = len(r["prompt"])
            for pos in range(start, start + len(r["cont"])):
                d = o.prompt_logprobs[pos]
                result.append({str(t): float(v.logprob) for t, v in d.items()})
        return result

    def run(self, job):
        name = job["name"]
        out = f"{O}/{name}"
        os.makedirs(out, mode=0o700, exist_ok=True)
        t = time.monotonic()
        edited = self.llm.apply_model(functools.partial(edit_fn, plan=job.get("plan", {})))[0]
        summary = dict(name=name, edited=edited, sets={})
        if job.get("hash"):
            summary["writer_digest"] = self.llm.apply_model(hash_fn)[0]
        # A set is a name (items file of the same name, job seed) or [name, items file, seed].
        # All sets of a job go into one batch, so that short sets do not wait for each other.
        groups = []
        for entry in job.get("sets", []):
            if isinstance(entry, str):
                set_name, items_name, seed = entry, entry, int(job.get("seed", 20261213))
            else:
                set_name, items_name, seed = entry[0], entry[1], int(entry[2])
            groups.append((set_name, load_items(items_name), seed))
        flat_items = [it for _, items, _ in groups for it in items]
        flat_seeds = [seed for _, items, seed in groups for _ in items]
        flat_recs = (self.generate(flat_items, flat_seeds, int(job.get("cap", CAP)), bool(job.get("keep_reasoning")))
                     if flat_items else [])
        start = 0
        for set_name, items, seed in groups:
            recs = flat_recs[start : start + len(items)]
            start += len(items)
            os.makedirs(f"{out}/{set_name}", mode=0o700, exist_ok=True)
            c = dict(n=len(recs))
            for it, rec in zip(items, recs):
                write_json(f"{out}/{set_name}/{it['id']}-{seed}.json", rec)
                for k in ("complete", "truncated", "loop", "empty", "n_reason", "n_out"):
                    c[k] = c.get(k, 0) + int(rec[k])
                c["cut_mid_answer"] = c.get("cut_mid_answer", 0) + int(rec["truncated"] and bool(rec["answer"]))
                c["no_final_answer"] = c.get("no_final_answer", 0) + int(rec["truncated"] and not rec["answer"])
            summary["sets"][set_name] = c
        if job.get("kl", True) and os.path.exists(f"{D}/items_kl.jsonl"):
            ref_path = f"{D}/kl_ref.json"
            if not os.path.exists(ref_path):
                if job.get("plan"):
                    raise RuntimeError("the first KL job must be the base model")
                ref = self.kl_reference()
            else:
                with open(ref_path) as f:
                    ref = json.load(f)
            lp = self.logprobs(ref)
            base_path = f"{D}/kl_base_logprobs.json"
            if not os.path.exists(base_path):
                if job.get("plan"):
                    raise RuntimeError("the first KL job must be the base model")
                write_json(base_path, lp)
            with open(base_path) as f:
                base = json.load(f)
            values = []
            for b, q in zip(base, lp):
                floor = min(q.values())
                values.append(sum(
                    __import__("math").exp(lb) * (lb - q.get(t, floor)) for t, lb in b.items()
                ))
            values.sort()
            summary["kl_mean"] = sum(values) / len(values)
            summary["kl_median"] = values[len(values) // 2]
            summary["kl_positions"] = len(values)
        summary["seconds"] = round(time.monotonic() - t, 1)
        write_json(f"{out}/summary.json", summary)
        open(f"{out}/done", "w").close()
        say(job=name, **{k: v for k, v in summary.items() if k != "name"})


def main():
    os.makedirs(O, mode=0o700, exist_ok=True)
    os.makedirs(J, mode=0o700, exist_ok=True)
    worker = Worker()
    idle = 0
    while True:
        pending = [
            p for p in sorted(glob.glob(f"{J}/*.json"))
            if not os.path.exists(f"{O}/{os.path.basename(p)[:-5]}/done")
        ]
        if not pending:
            if os.path.exists(f"{J}/STOP"):
                say(stage="stopped")
                return
            idle += 1
            if idle % 150 == 0:
                say(stage="idle")
            time.sleep(2)
            continue
        idle = 0
        with open(pending[0]) as f:
            job = json.load(f)
        try:
            worker.run(job)
        except Exception as exc:  # report the type only; never data
            say(job=job.get("name"), failed=type(exc).__name__)
            os.makedirs(f"{O}/{job.get('name')}", mode=0o700, exist_ok=True)
            write_json(f"{O}/{job.get('name')}/failed.json", dict(error=type(exc).__name__))
            open(f"{O}/{job.get('name')}/done", "w").close()


if __name__ == "__main__":
    main()
