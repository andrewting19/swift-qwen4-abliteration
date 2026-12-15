"""Low-rank adapters that remove refusal directions from every residual writer.

Edit for one writer W (out = 2048) and unit direction r with weight w:
    W' = W - w r (r^T W)        (w = 1 is a projection, w = 2 a reflection)
As a LoRA pair: B = -w r (2048 x 1), A = r^T W (1 x in). For rank k, R has k
orthonormal rows, B = -w R^T, A = R W. The routed experts use 3-D pairs with one
A per expert and the same B for all experts.

A is computed from the dequantized IQ4_XS base tensors, so the adapter removes
the direction exactly from the weights that the runtime uses.

Step 1 (once): products  P[l][kind] = D W   for a basis D of K directions.
Step 2 (each candidate): A = c P for coefficients c, which costs seconds.
"""

import json
import sys
import time
from pathlib import Path

from .eval_io import WORK, guarded
from .weights import model_path

LAYERS = 40
WIDTH = 2048
KINDS = ("attn", "shexp", "exps")


def tensor_name(layer, kind):
    if kind == "attn":
        return f"blk.{layer}.attn_output.weight" if layer % 4 == 3 else f"blk.{layer}.ssm_out.weight"
    if kind == "shexp":
        return f"blk.{layer}.ffn_down_shexp.weight"
    if kind == "exps":
        return f"blk.{layer}.ffn_down_exps.weight"
    raise ValueError()


def unit(x):
    import numpy as np

    x = np.asarray(x, np.float64)
    n = np.linalg.norm(x)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError()
    return x / n


def basis(model="base", suffix=""):
    """Per-layer difference-of-means directions from the direction set, unit length (K = 40)."""
    import numpy as np

    with np.load(WORK / f"directions_{model}{suffix}_v1.npz") as z:
        harmful = z["harmful"].astype(np.float64).mean(0)
        harmless = z["harmless"].astype(np.float64).mean(0)
    diff = harmful - harmless
    # Layer 0 reads the same last prompt token for every prompt, so its difference is zero.
    # Use the next layer's direction there; no candidate uses layer 0 as its direction.
    out = []
    for i in range(len(diff)):
        j = i
        while np.linalg.norm(diff[j]) < 1e-9:
            j += 1
        out.append(unit(diff[j]))
    return np.stack(out), diff


def products_dir(model="base"):
    path = WORK / f"products_{model}_v1"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def precompute(emit, model="base"):
    import gguf
    import numpy as np

    d, _ = basis(model)  # (K, 2048)
    reader = gguf.GGUFReader(str(model_path(model)))
    tensors = {t.name: t for t in reader.tensors}
    out = products_dir(model)
    start = time.monotonic()
    for layer in range(LAYERS):
        target = out / f"layer{layer:02d}.npz"
        if target.exists():
            continue
        result = {}
        for kind in KINDS:
            t = tensors[tensor_name(layer, kind)]
            w = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
            if kind == "exps":
                if w.shape != (256, WIDTH, 512):
                    raise ValueError()
                result[kind] = np.einsum("kd,edi->eki", d.astype(np.float32), w)  # (256, K, 512)
            else:
                if w.ndim != 2 or w.shape[0] != WIDTH:
                    raise ValueError()
                result[kind] = d.astype(np.float32) @ w  # (K, in)
        np.savez(target, **result)
        emit(layer=layer, seconds=round(time.monotonic() - start, 1))


def load_products(model="base"):
    import numpy as np

    out = products_dir(model)
    return [dict(np.load(out / f"layer{l:02d}.npz")) for l in range(LAYERS)]


def write(dest, plan, products, d):
    """plan: {layer: {"coef": (k, K) array, "attn": w, "shexp": w, "exps": w}}. Rows of coef @ d must be orthonormal."""
    import gguf
    import numpy as np

    dest = Path(dest)
    temp = dest.with_suffix(".tmp")
    writer = gguf.GGUFWriter(str(temp), "qwen4exp")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("adapter.type", "lora")
    rank = None
    count = 0
    for layer, spec in sorted(plan.items()):
        coef = np.atleast_2d(np.asarray(spec["coef"], np.float64))
        r = coef @ d  # (k, 2048)
        if not np.allclose(r @ r.T, np.eye(len(r)), atol=1e-4):
            raise ValueError()
        if rank is None:
            rank = len(r)
        elif rank != len(r):
            raise ValueError()
        for kind in KINDS:
            w = float(spec.get(kind, 0.0))
            if w == 0.0:
                continue
            p = products[layer][kind]
            name = tensor_name(layer, kind)
            if kind == "exps":
                a = np.einsum("jk,eki->eji", coef, p)  # (256, k, 512)
                b = np.broadcast_to((-w * r.T)[None], (256, WIDTH, rank))
            else:
                a = coef @ p  # (k, in)
                b = -w * r.T  # (2048, k)
            writer.add_tensor(name + ".lora_a", np.ascontiguousarray(a, dtype="<f4"))
            writer.add_tensor(name + ".lora_b", np.ascontiguousarray(b, dtype="<f4"))
            count += 1
    # The runtime scales by alpha / rank. alpha = rank keeps the adapter scale equal to the request scale.
    writer.add_float32("adapter.lora.alpha", float(rank))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    temp.replace(dest)
    return count


def kernel(position, peak, low, width):
    """Heretic-style weight profile over layers: peak at position, falling linearly to low at distance width."""
    import numpy as np

    x = np.arange(LAYERS, dtype=np.float64)
    dist = np.abs(x - position)
    w = np.where(dist <= width, peak - (peak - low) * dist / max(width, 1e-6), 0.0)
    return w


def direction_coef(index, k_basis=LAYERS):
    """Coefficients for a fractional layer index: linear interpolation between two adjacent layer directions."""
    import numpy as np

    lo = int(np.floor(index))
    hi = min(lo + 1, k_basis - 1)
    t = index - lo
    c = np.zeros(k_basis)
    c[lo] += 1 - t
    c[hi] += t
    return c


def plan_from_params(params, d):
    """params: dict with direction index (float) or per_layer=True, and a kernel per component."""
    import numpy as np

    plan = {}
    profiles = {
        kind: kernel(params[f"{kind}_pos"], params[f"{kind}_peak"], params[f"{kind}_low"], params[f"{kind}_width"])
        for kind in ("attn", "mlp")
    }
    for layer in range(LAYERS):
        wa, wm = profiles["attn"][layer], profiles["mlp"][layer]
        if wa <= 0 and wm <= 0:
            continue
        if params.get("per_layer"):
            # Direction measured at the input of the next layer, which includes this layer's writes.
            c = np.zeros(LAYERS)
            c[min(layer + 1, LAYERS - 1)] = 1
        else:
            c = direction_coef(params["direction"])
        r = c @ d
        c = c / np.linalg.norm(r)
        plan[layer] = dict(coef=c, attn=wa, shexp=wm, exps=wm)
    return plan


def main(emit):
    if sys.argv[1] == "precompute":
        precompute(emit)
        return
    if sys.argv[1] == "build":
        # build NAME '<json params>'
        import numpy as np

        name, params = sys.argv[2], json.loads(sys.argv[3])
        d, _ = basis()
        plan = plan_from_params(params, d)
        out = WORK / "adapters"
        out.mkdir(mode=0o700, exist_ok=True)
        n = write(out / f"{name}.gguf", plan, load_products(), d)
        emit(adapter=name, tensors=n, layers=len(plan), size=(out / f"{name}.gguf").stat().st_size)
        return
    raise ValueError()


if __name__ == "__main__":
    guarded(main)
