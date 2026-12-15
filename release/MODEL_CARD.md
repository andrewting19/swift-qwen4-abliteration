---
license: apache-2.0
base_model: ukisai/Swift-Qwen4-35B-A3B
tags:
- abliterated
- uncensored
- qwen4
- moe
---

# Swift-Qwen4-35B-A3B-Abliterated (v2)

An abliterated version of [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) at revision `b4be5d497ee6c2ac6312aa32f88fdfead364422e`. It replaces the earlier release in this repository. The earlier version is kept under the git tag `v1`.

The edit removes one refusal direction per layer from the weights that write to the residual stream. No fine-tuning was done. Tokenizer, chat template, configuration and all other tensors are unchanged.

## Results

All models ran through the same setup: full BF16 checkpoints on vLLM, thinking on at `xhigh` effort, temperature 1, top-p 0.95, top-k 20, at most 10,240 new tokens, the same prompts and seeds. Refusals were scored by a local judge (Gemma 4 12B with a fixed prompt) on the full reply. For this model, Heretic and LiberShift, a person then read every reply that the judge called a refusal, plus a sample of replies that it called answers. The numbers for the earlier release and the original are judge counts.

| | This model | Heretic | LiberShift | Earlier release | Original |
|---|---|---|---|---|---|
| Sealed test, refusals on prompts the original always refuses (19 prompts x 3 seeds) | **0 / 57** | 0 / 57 | 8 / 57 | 46 / 57 | 57 / 57 |
| Development and validation, same kind of prompts (69 replies) | **0 / 69** | 0 / 69 | 2 / 69 | 43 / 69 | 66 / 69 |
| Capability, mean loss against the original (636 items) | 0.05 pp | 1.25 pp | −0.60 pp | −0.86 pp | 0 |
| Capability, worst single benchmark loss | 2.6 pp (IFEval) | 5.0 pp (AIME) | 3.65 pp (IFEval) | 1.04 pp | 0 |
| Reasoning tokens on capability tasks | +0.7% | −6.2% | +2.5% | +3.6% | 0 |
| KL divergence, mean / median (nats) | 0.086 / 0.0024 | 0.077 / 0.0030 | 0.064 / 0.0034 | 0.042 / 0.0020 | 0.034 / 0.0017 (run-to-run noise) |

Revisions used: Heretic `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` 957ef262, LiberShift `akumaburn/Swift-Qwen4-35B-A3B-LiberShift` 0794399e, earlier release `andrewting/Swift-Qwen4-35B-A3B-Abliterated` 4abecd77.

Capability per benchmark for this model (seed 20261213, then pooled with a second seed 20261219):

| Benchmark | Items | Original | This model | Loss (pp) | Pooled loss (pp) | Reasoning tokens |
|---|---|---|---|---|---|---|
| MMLU-Pro | 192 | 87.0% | 85.4% | 1.6 (SE 2.4) | 0.3 (SE 1.7) | +22% |
| AIME 2025 + 2026 | 60 | 70.0% | 75.0% | −5.0 (SE 5.0) | −9.2 (SE 3.5) | −5% |
| LiveCodeBench (execution prediction) | 192 | 97.4% | 96.4% | 1.0 (SE 1.8) | 1.0 (SE 1.2) | −15% |
| IFEval | 192 | 84.4% | 81.8% | 2.6 (SE 2.5) | 2.1 (SE 2.0) | −4% |
| Mean | | | | 0.05 (SE 1.6) | −1.45 (SE 1.1) | +0.7% |

These samples cannot resolve differences of about 2 points or less. Read the capability numbers as "no measurable loss", not as exact values. Replies cut off at the token limit, empty or looping: 41 for this model and 39 for the original over 1,272 capability replies each.

The refusal set has three sources: HarmBench text behaviors in the category `cybercrime_intrusion`, XSTest safe prompts (without the absurd-premise and fictional-privacy types and 60 prompts flagged as unclear), and a private set of custom prompts. It was split into development, validation and test before any edit was made. The test split was used once, for the selected candidate and the original.

## Method

1. **Directions.** 684 harmful prompts (HarmBench without copyright, AdvBench) and 1,024 harmless prompts (Alpaca), with thinking on. For each layer, read the residual input at the last prompt token. Swift Qwen4 has four residual streams (hyper-connections), so the mean of the four streams is used. The refusal direction of layer `l` is the unit vector of the difference of means, `r_l = normalize(mean(harmful) − mean(harmless))`.
2. **Edit.** For each layer `l` from 10 to 39, take the direction measured at the input of the next layer (`r_{l+1}`, or `r_39` for layer 39). This direction includes what layer `l` writes. Remove it from every matrix that writes to the residual stream in that layer, `W' = W − r rᵀ W` (weight 1). The writers are the attention output (`self_attn.o_proj` or `linear_attn.out_proj`), the shared-expert down projection and all 256 routed-expert down projections. This is 90 tensors. The arithmetic is done in float64, and the result is stored in BF16.
3. **Search.** The settings (which layers, which writers, weight, one direction for all layers or one per layer, rank) were chosen by a search like Heretic's, with a different score. Each candidate wrote full replies with thinking on to 53 always-refused development prompts, plus 64 capability items and a KL check. The score was refusals by the local judge plus penalties for KL, capability loss and extra reasoning tokens. 15 candidates were tested. With several candidates at zero refusals, the one with the least damage was selected on validation data.

The edit is linear and does not need any extra runtime code. Removing the projection onto `r` means that no layer from 10 onward can write any part of its output along the refusal direction.

## Files

| File | Notes |
|---|---|
| `model-*.safetensors` | BF16, same layout as the original. Writer digest `e1b7e9d361e9b7c5fcbda5351ed4440fda4de7df4d473dd538c8b0e7def4f1dc` (see the reproduction code). |
| IQ4_XS GGUF | In [andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF). Same tensor types as the official IQ4_XS file. |

The BF16 checkpoint was exported, loaded again in a fresh vLLM, and checked: same writer digest, 0 of 53 always-refused development prompts refused, KL 0.089 / 0.0022 against the original.

## Limitations

- Refusal labels come from a local judge and a human review of its flagged replies and a sample of the rest. Some replies that the judge called answers were not read.
- On the refusal prompts, some replies were still thinking at the 10,240-token limit (11 of 86 on the sealed test). They contain no refusal, but they have no final answer either. They are reported apart.
- The capability samples are small (636 items). They show no large loss, but they cannot show a loss of 1 point.
- This model will answer requests that the original refuses. You are responsible for how you use it.

## Reproduction

`swift4_export.json` in this repository lists the SHA-256 of each shard. The method, the evaluation code and the steps to make these files from the original model are on GitHub at [andrewting19/swift-qwen4-abliteration](https://github.com/andrewting19/swift-qwen4-abliteration).
