"""Write an edited BF16 checkpoint (or only its hashes) from the base Hugging Face checkpoint.

Standalone: runs in the vLLM container on the GPU VM and on gpuhost. Prints only names and numbers.
The edit is the same as vllm_worker.edit_fn, in float64 on the CPU:
  W' = W - w Q Q^T W, Q = orthonormal basis of the plan directions for that layer.
Usage:
  python3 export_bf16.py PLAN.json SRC_DIR DST_DIR          write the edited checkpoint
  python3 export_bf16.py PLAN.json SRC_DIR --hash-only      only print the sha256 of each edited shard
"""

import hashlib
import json
import os
import re
import shutil
import sys

WRITER = re.compile(
    r"^model\.language_model\.layers\.(\d+)\."
    r"(self_attn\.o_proj\.weight|linear_attn\.out_proj\.weight|mlp\.shared_expert\.down_proj\.weight|mlp\.experts\.down_proj)$"
)


def kind_of(part):
    if part.startswith(("self_attn", "linear_attn")):
        return "attn"
    return "shexp" if "shared_expert" in part else "exps"


def edit(tensor, rows, w):
    import torch

    Q = torch.linalg.qr(torch.tensor(rows, dtype=torch.float64).T)[0].T
    out = torch.empty_like(tensor)
    if tensor.dim() == 2:
        o = tensor.double()
        out.copy_((o - w * (Q.T @ (Q @ o))).to(tensor.dtype))
    else:
        for e in range(0, tensor.shape[0], 32):
            o = tensor[e : e + 32].double()
            proj = torch.einsum("kh,ehi->eki", Q, o)
            out[e : e + 32].copy_((o - w * torch.einsum("kh,eki->ehi", Q, proj)).to(tensor.dtype))
    return out


def main():
    import torch
    from safetensors import safe_open
    from safetensors.torch import save, save_file

    plan_path, src = sys.argv[1], sys.argv[2]
    hash_only = sys.argv[3] == "--hash-only"
    dst = None if hash_only else sys.argv[3]
    plan = json.load(open(plan_path))
    plan = plan.get("plan", plan)
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    if dst:
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(src):
            if not name.endswith(".safetensors") and os.path.isfile(os.path.join(src, name)):
                shutil.copy2(os.path.join(src, name), os.path.join(dst, name))
    edited, hashes, writers = 0, {}, {}
    for shard in shards:
        tensors = {}
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            meta = f.metadata()
            for key in f.keys():
                t = f.get_tensor(key)
                m = WRITER.match(key)
                if m:
                    spec = plan.get(str(int(m.group(1)))) or {}
                    w = float(spec.get(kind_of(m.group(2)), 0.0))
                    if w != 0.0:
                        t = edit(t, spec["R"] if "R" in spec else [spec["r"]], w)
                        edited += 1
                    writers[(int(m.group(1)), kind_of(m.group(2)))] = hashlib.sha256(
                        t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                tensors[key] = t
        if hash_only:
            hashes[shard] = hashlib.sha256(save(tensors, metadata=meta)).hexdigest()
        else:
            path = os.path.join(dst, shard)
            save_file(tensors, path, metadata=meta)
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 24), b""):
                    h.update(block)
            hashes[shard] = h.hexdigest()
        print(json.dumps(dict(shard=shard, edited_so_far=edited)), flush=True)
    # Same digest as vllm_worker.hash_fn over the weights in GPU memory.
    order = [(layer, kind) for layer in range(40) for kind in ("attn", "shexp", "exps")]
    writer_digest = (hashlib.sha256("".join(writers[k] for k in order).encode()).hexdigest()
                     if all(k in writers for k in order) else None)
    summary = dict(edited=edited, shards=len(shards), sha256=hashes, writer_digest=writer_digest)
    if dst:
        json.dump(summary, open(os.path.join(dst, "swift4_export.json"), "w"), indent=1)
    print(json.dumps(dict(edited=edited, shards=len(shards), writer_digest=writer_digest,
                          digest=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())))


if __name__ == "__main__":
    main()
