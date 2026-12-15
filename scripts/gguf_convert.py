"""Convert the base Hugging Face checkpoint to a BF16 GGUF with a candidate edit applied on the fly.

Runs on gpuhost with the llama.cpp converter (CPU only, low memory). Each writer tensor gets the same
edit as export_bf16.edit (W' = W - w Q Q^T W in float64), as a lazy step, so only one tensor is in memory.
At the end it prints the writer digest, which must equal the digest of the GPU edit (export summary).
Prints only names and numbers.
Usage:
  python gguf_convert.py LLAMA_CPP_DIR PLAN.json SRC_DIR OUT.gguf [extra converter args]
"""

import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "swift4_abliteration"))
from export_bf16 import edit, kind_of  # noqa: E402

# Names after the converter's filter_tensors, which removes "language_model.".
WRITER = re.compile(
    r"^model\.layers\.(\d+)\."
    r"(self_attn\.o_proj\.weight|linear_attn\.out_proj\.weight|mlp\.shared_expert\.down_proj\.weight|mlp\.experts\.down_proj)$"
)


def main():
    llama, plan_path, src, out = sys.argv[1:5]
    extra = sys.argv[5:]
    sys.path.insert(0, llama)
    sys.path.insert(0, os.path.join(llama, "gguf-py"))
    import torch
    from conversion.base import LazyTorchTensor, ModelBase

    plan = json.load(open(plan_path))
    plan = plan.get("plan", plan)
    writers, counts = {}, dict(edited=0, writers=0)

    def apply(t, layer, kind, w, rows):
        if w != 0.0:
            t = edit(t, rows, w)
        writers[(layer, kind)] = hashlib.sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
        return t

    original = ModelBase.index_tensors

    def index_tensors(self, *args, **kwargs):
        tensors = original(self, *args, **kwargs)
        for name, gen in list(tensors.items()):
            m = WRITER.match(name)
            if not m or int(m.group(1)) >= 40:
                continue
            layer, kind = int(m.group(1)), kind_of(m.group(2))
            spec = plan.get(str(layer)) or {}
            w = float(spec.get(kind, 0.0))
            rows = spec["R"] if "R" in spec else [spec["r"]] if "r" in spec else None
            counts["writers"] += 1
            counts["edited"] += w != 0.0

            def new_gen(gen=gen, layer=layer, kind=kind, w=w, rows=rows):
                src_t = gen()
                if isinstance(src_t, LazyTorchTensor):
                    return LazyTorchTensor(meta=src_t._meta, args=(src_t,),
                                           func=lambda t: apply(t, layer, kind, w, rows))
                return apply(src_t, layer, kind, w, rows)

            tensors[name] = new_gen
        print(json.dumps(dict(stage="indexed", writers=counts["writers"], edited=counts["edited"])), flush=True)
        return tensors

    ModelBase.index_tensors = index_tensors
    sys.argv = ["convert_hf_to_gguf.py", src, "--outfile", out, "--outtype", "bf16", *extra]
    import convert_hf_to_gguf

    convert_hf_to_gguf.main()
    order = [(layer, kind) for layer in range(40) for kind in ("attn", "shexp", "exps")]
    digest = (hashlib.sha256("".join(writers[k] for k in order).encode()).hexdigest()
              if all(k in writers for k in order) else None)
    print(json.dumps(dict(stage="done", writers_hashed=len(writers), edited=counts["edited"], writer_digest=digest)))


if __name__ == "__main__":
    main()
