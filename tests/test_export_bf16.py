"""Dummy-data test for export_bf16 (invented tensors only)."""
import hashlib, json, os, subprocess, sys, tempfile

import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "src", "swift4_abliteration", "export_bf16.py")


def test_export(tmp_path):
    tmp = str(tmp_path)
    g = torch.Generator().manual_seed(0)
    t = {
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn(8, 6, generator=g).bfloat16(),
        "model.language_model.layers.1.linear_attn.out_proj.weight": torch.randn(8, 6, generator=g).bfloat16(),
        "model.language_model.layers.1.mlp.shared_expert.down_proj.weight": torch.randn(8, 3, generator=g).bfloat16(),
        "model.language_model.layers.1.mlp.experts.down_proj": torch.randn(4, 8, 3, generator=g).bfloat16(),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.randn(4, 6, 8, generator=g).bfloat16(),
    }
    src = os.path.join(tmp, "src")
    os.makedirs(src)
    save_file(dict(list(t.items())[:2]), os.path.join(src, "a.safetensors"), metadata={"format": "pt"})
    save_file(dict(list(t.items())[2:]), os.path.join(src, "b.safetensors"), metadata={"format": "pt"})
    wm = {k: ("a.safetensors" if i < 2 else "b.safetensors") for i, k in enumerate(t)}
    json.dump({"weight_map": wm}, open(os.path.join(src, "model.safetensors.index.json"), "w"))
    r = torch.randn(8, generator=g).tolist()
    r2 = torch.randn(8, generator=g).tolist()
    plan = {"plan": {"0": {"r": r, "attn": 1.0, "shexp": 0.0, "exps": 0.0},
                     "1": {"R": [r, r2], "attn": 1.0, "shexp": 0.5, "exps": 1.25}}}
    pp = os.path.join(tmp, "plan.json")
    json.dump(plan, open(pp, "w"))
    dst = os.path.join(tmp, "dst")
    out = subprocess.run([sys.executable, SCRIPT, pp, src, dst], capture_output=True, text=True, check=True).stdout
    last = json.loads(out.strip().splitlines()[-1])
    assert last["edited"] == 4, last
    h = subprocess.run([sys.executable, SCRIPT, pp, src, "--hash-only"], capture_output=True, text=True, check=True).stdout
    assert json.loads(h.strip().splitlines()[-1])["digest"] == last["digest"]
    from safetensors.torch import load_file
    b = load_file(os.path.join(dst, "b.safetensors"))
    Q = torch.linalg.qr(torch.tensor([r, r2], dtype=torch.float64).T)[0].T
    W = t["model.language_model.layers.1.mlp.experts.down_proj"].double()
    want = (W - 1.25 * torch.einsum("kh,eki->ehi", Q, torch.einsum("kh,ehi->eki", Q, W))).bfloat16()
    assert torch.equal(b["model.language_model.layers.1.mlp.experts.down_proj"], want)
    assert torch.equal(b["model.language_model.layers.1.mlp.experts.gate_up_proj"],
                       t["model.language_model.layers.1.mlp.experts.gate_up_proj"])
    # The edited direction is removed: Q W' is near zero for w = 1.
    a = load_file(os.path.join(dst, "a.safetensors"))
    q1 = torch.tensor(r, dtype=torch.float64)
    q1 = q1 / q1.norm()
    assert (q1 @ a["model.language_model.layers.0.self_attn.o_proj.weight"].double()).abs().max() < 0.05
    print("ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_export(d)
