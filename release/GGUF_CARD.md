---
license: apache-2.0
base_model: andrewting/Swift-Qwen4-35B-A3B-Abliterated
tags:
- gguf
- abliterated
- uncensored
- qwen4
---

# Swift-Qwen4-35B-A3B-Abliterated (v2), GGUF

IQ4_XS quantization of [andrewting/Swift-Qwen4-35B-A3B-Abliterated](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated). The main repository has the method, the evaluation and the comparison with other versions. Code: [andrewting19/swift-qwen4-abliteration](https://github.com/andrewting19/swift-qwen4-abliteration).

![Scorecard comparing this model, Heretic, LiberShift, the earlier release and the original model on refusals, average benchmark score and reasoning tokens.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/scorecard.png)

| File | Size | SHA-256 |
|---|---|---|
| `Swift-Qwen4-35B-A3B-Abliterated-IQ4_XS.gguf` | 32,036,540,544 bytes | `674981d0147b60277b738143ee4ab6c15d4e9ba8b36788b4b89c831291855491` |

## How it was made

- Converted with the llama.cpp b13269 converter from the original BF16 checkpoint, with the same edit applied to each writer tensor during conversion. The writer digest equals the digest of the tested BF16 weights.
- Quantized with `llama-quantize` b13269. Each tensor has the same type as in the official IQ4_XS file of [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF): Q8_0 for attention, shared experts and the linear-attention output, Q4_K for the routed-expert down projections, IQ4_XS for the routed-expert gate and up projections, IQ4_NL for the per-layer embedding table.
- Importance matrix from [mradermacher/Swift-Qwen4-35B-A3B-i1-GGUF](https://huggingface.co/mradermacher/Swift-Qwen4-35B-A3B-i1-GGUF) (computed on the original model).
- Text only. The vision tower is not included.

## Checks

Checked with the Betelgeuse runtime on an RTX 4060 (llama.cpp based), thinking on at `xhigh`, at most 10,240 new tokens.

- The file loads, and its SHA-256 matches the table above.
- 0 refusals in 49 replies to prompts that the original model always refuses (development and validation splits, judged by a local Gemma 4 12B). The BF16 model also had 0 on the same prompts. 7 replies were still thinking at the token limit, and 2 were cut off inside the answer. There were no loops and no empty replies.
- KL divergence against the official IQ4_XS of the original model, on the same runtime: mean 0.065, median 0.0008 nats (128 positions on fixed public prefixes). Heretic's IQ4_XS on the same runtime: mean 0.082, median 0.0010.

It needs a llama.cpp build with support for the `qwen4exp` architecture (b13269 or later).
