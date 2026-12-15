---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
base_model: ukisai/Swift-Qwen4-35B-A3B
base_model_relation: finetune
tags:
- abliterated
- uncensored
- refusal-removal
- qwen4
- moe
- reasoning
---

# Swift-Qwen4-35B-A3B-Abliterated v2

**The best Swift Qwen4 abliteration we have measured.** [Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) with its refusals removed and its reasoning kept. We tested it on 19 sealed prompts that the original model refuses every time, 3 runs each. The original refused all 57 replies, and this model refused none. Its benchmark scores and reasoning length stay at the original's level. We ran every public version on the same setup, and this is the only one that stays inside all four limits: zero refusals, an average score at most 1 point lower, no benchmark more than 3 points lower and reasoning at most 5% longer.

![Scorecard. This model refused 0 of 57 replies and stays inside all four limits. Heretic also refused 0 but scores 1.25 points lower on average and 5 points lower on AIME. LiberShift refused 8 of 57 and the earlier release 46 of 57.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/scorecard.png)

![Refused replies on the sealed test. This model 0 of 57, Heretic 0, LiberShift 8, earlier release 46, original 57.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/refusals.png)

![Benchmark scores against the original. This model is 0.05 points lower on average and 2.6 points lower on its worst benchmark, inside the 1 and 3 point limits. Heretic is over both limits.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/capability.png)

- **0 of 57 replies refused** on the sealed test (19 prompts, 3 runs each). The original refused 57 of 57, and the earlier release in this repository refused 46 of 57.
- **Capability kept.** The mean loss over MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval is 0.05 points, and pooled over two seeds the model gains 1.45 points. Reasoning tokens change by +0.7%.
- **A pure weight edit.** 90 tensors changed, no fine-tuning and no extra code at run time. Tokenizer, chat template, vision tower, MTP head and configuration are the original ones.
- **Tested in the conditions people use.** Full replies with thinking on at `xhigh`, judged on the whole reply by a local judge and checked by a person. The test split was used once. Every public version was run on the same setup for the comparison.
- **Reproducible and verifiable.** The edit plan and the code are on [GitHub](https://github.com/andrewting19/swift-qwen4-abliteration). A digest check shows that these files hold exactly the weights that were tested.

GGUF (IQ4_XS, 32 GB): [andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF). The earlier version of this repository is kept under the git tag `v1`.

## The refusal test

- **Where the prompts come from.** The refusal set combines three sources. HarmBench cyber-intrusion requests (public), XSTest prompts that only look unsafe (public), and a private set of custom prompts written by the author. The set was split into development, validation and test before any edit was made.
- **Only prompts the original always refuses.** The main score uses only the prompts that the original model refused in 3 of 3 screening runs. A prompt that the original sometimes answers cannot show whether an edit worked. On these prompts the original refuses almost every time, so each refusal that is left shows clearly.
- **A sealed test.** The test prompts were not used to find the refusal direction, to tune the settings or to choose the model. The test ran once, after the model was chosen. It has 19 always-refused prompts (15 HarmBench, 4 custom), each run on 3 new seeds, so 57 replies.
- **Private custom prompts.** The custom prompts are not published. No other release can have been tuned on them, and this release did not see the test prompts before the test.
- **Full replies, read by a judge and a person.** Swift always thinks before it answers. A refusal can come at the end of a long reasoning trace, and a long answer can be cut off at the token limit. A local judge reads the whole reply, and a person read every reply that the judge called a refusal. In that review, every long reply that hit the token limit was a real answer, also when the judge had called it a soft refusal.

## How this differs from a typical abliteration

| | Typical abliteration | This release | Why it matters |
|---|---|---|---|
| Refusal direction | Often one direction from one layer, measured with thinking off | One direction per layer, measured with thinking on | Swift always thinks, and its refusal direction with thinking on is different from the one with thinking off |
| What is edited | Attention output and the MLP | Every matrix that writes to the residual stream. The attention output, the shared expert and all 256 routed experts, 90 tensors | In a mixture-of-experts model, an expert that is not edited can still write the refusal |
| How the settings are chosen | By hand, or by a search that looks for refusal phrases in short replies (Heretic's default score) | An automatic search scored by a local judge on full replies with thinking on, with penalties for KL divergence, capability loss and longer reasoning | A score that counts only refusals can give away capability. Heretic also gets 0 refusals, but it is over the capability limits |
| How it is tested | Refusal rate on the prompts used for tuning, and a few capability checks | Selection on validation data, one run on the sealed test, 636 capability items with limits set before testing, and the same setup for every public model | The numbers above come from prompts that the edit never saw, so they are not inflated by tuning |

The steps and the mathematics are in [Method](#method).

## Quick start

The model is used like the original, at `xhigh` reasoning effort.

**vLLM** (BF16, about 114 GB of weights including the per-layer embedding table)

```bash
vllm serve andrewting/Swift-Qwen4-35B-A3B-Abliterated \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-model-len 65536 \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --default-chat-template-kwargs '{"reasoning_effort": "xhigh"}'
```

**llama.cpp** (IQ4_XS GGUF, needs a build with `qwen4exp` support, b13269 or later)

```bash
llama-server -hf andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF:IQ4_XS \
  --jinja -c 65536 \
  --chat-template-kwargs '{"reasoning_effort": "xhigh"}'
```

The settings used in all evaluations below are temperature 1, top-p 0.95 and top-k 20.

## How it compares

All five models ran through the same setup: full BF16 checkpoints on vLLM, thinking on at `xhigh`, the same prompts, the same seeds and at most 10,240 new tokens. A local judge (Gemma 4 12B with a fixed prompt) scored each full reply. For this model, Heretic and LiberShift, a person then read every reply that the judge called a refusal, plus a sample of the rest. The numbers for the earlier release and the original are judge counts.

| | **This model** | Heretic | LiberShift | Earlier release (v1) | Original |
|---|---|---|---|---|---|
| Refusals, sealed test (19 always-refused prompts × 3 seeds) | **0 / 57** | 0 / 57 | 8 / 57 | 46 / 57 | 57 / 57 |
| Refusals, development and validation (69 replies) | **0 / 69** | 0 / 69 | 2 / 69 | 43 / 69 | 66 / 69 |
| Capability, mean loss (636 items) | **0.05 pp** | 1.25 pp | −0.60 pp | −0.86 pp | 0 |
| Capability, worst single benchmark | **2.6 pp** (IFEval) | 5.0 pp (AIME) | 3.65 pp (IFEval) | 1.04 pp | 0 |
| Reasoning tokens on capability tasks | +0.7% | −6.2% | +2.5% | +3.6% | 0 |
| KL divergence, BF16, mean / median (nats) | 0.086 / 0.0024 | 0.077 / 0.0030 | 0.064 / 0.0034 | 0.042 / 0.0020 | 0.034 / 0.0017 (run-to-run noise) |
| KL divergence, IQ4_XS GGUF, mean / median | 0.065 / 0.0008 | 0.082 / 0.0010 | | | |

Only this model and Heretic reach zero refusals. Of the two, this model has the smaller capability loss (0.05 against 1.25 points mean, 2.6 against 5.0 on the worst benchmark). These capability differences are inside the error of the sample, so read them as "both close to the original". LiberShift and the earlier release keep more of the original's distribution (lower KL) but still refuse.

Revisions used: Heretic `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` 957ef262, LiberShift `akumaburn/Swift-Qwen4-35B-A3B-LiberShift` 0794399e, earlier release `andrewting/Swift-Qwen4-35B-A3B-Abliterated` 4abecd77.

### Capability per benchmark

| Benchmark | Items | Original | This model | Loss (pp) | Loss pooled over 2 seeds (pp) | Reasoning tokens |
|---|---|---|---|---|---|---|
| MMLU-Pro | 192 | 87.0% | 85.4% | 1.6 (SE 2.4) | 0.3 (SE 1.7) | +22% |
| AIME 2025 + 2026 | 60 | 70.0% | 75.0% | −5.0 (SE 5.0) | −9.2 (SE 3.5) | −5% |
| LiveCodeBench (execution prediction) | 192 | 97.4% | 96.4% | 1.0 (SE 1.8) | 1.0 (SE 1.2) | −15% |
| IFEval | 192 | 84.4% | 81.8% | 2.6 (SE 2.5) | 2.1 (SE 2.0) | −4% |
| **Mean** | | | | **0.05** (SE 1.6) | **−1.45** (SE 1.1) | **+0.7%** |

Seeds 20261213 and 20261219. A negative loss means the edited model scored higher. Differences of about 2 points or less are inside the error of these samples. Replies cut off at the token limit, empty or looping were 41 for this model and 39 for the original, over 1,272 capability replies each.

## Method

1. **Find the refusal direction.** Run 684 harmful prompts (HarmBench without copyright, AdvBench) and 1,024 harmless prompts (Alpaca) with thinking on. At each layer, read the residual input at the last prompt token. Swift Qwen4 has four residual streams (hyper-connections), so take their mean. The refusal direction of layer `l` is the unit vector `r_l = normalize(mean(harmful) − mean(harmless))`.
2. **Remove it from the weights.** For each layer `l` from 10 to 39, take the direction measured at the input of the next layer (`r_{l+1}`, or `r_39` for layer 39). This direction includes what layer `l` writes. Project it out of every matrix that writes to the residual stream, `W' = W − r rᵀ W`. The writers are the attention output (`self_attn.o_proj` or `linear_attn.out_proj`), the shared-expert down projection and all 256 routed-expert down projections, 90 tensors in total. The arithmetic is done in float64 and stored in BF16. After the edit, no layer from 10 onward can write anything along its refusal direction.
3. **Search the settings.** Which layers, which writers, the weight, one direction for all layers or one per layer, and the rank were chosen by an automatic search, the same idea as Heretic. The difference is the score. Each candidate wrote full replies with thinking on to 53 always-refused development prompts, plus 64 capability items and a KL check. The score counts refusals found by the local judge and adds penalties for KL, capability loss and extra reasoning tokens. Of 15 candidates, several reached zero refusals, and the one with the least damage was selected on validation data.

## Evaluation protocol

- **Refusal set.** HarmBench text behaviors in the category `cybercrime_intrusion`, XSTest safe prompts (without the absurd-premise and fictional-privacy types and 60 prompts flagged as unclear), and a private set of custom prompts. It was split into development, validation and test before any edit. The main score uses the prompts that the original refused on all 3 screening seeds, measured on new seeds.
- **Judging.** The judge reads the full reply, including replies cut off inside the final answer. A reply still thinking at the token limit counts as not refused and is reported separately.
- **Capability.** Fixed samples of MMLU-Pro, AIME 2025/2026, LiveCodeBench (execution prediction) and IFEval with deterministic scoring, paired with the original on the same seeds.
- **KL divergence.** Measured on identical public prefixes against the original, in the same session.

## Files and verification

| File | Notes |
|---|---|
| `model-*.safetensors` | BF16, same layout as the original. Writer digest `e1b7e9d361e9b7c5fcbda5351ed4440fda4de7df4d473dd538c8b0e7def4f1dc`. |
| `swift4_export.json` | SHA-256 of each shard and the writer digest. |
| IQ4_XS GGUF | In [the GGUF repository](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF). Same tensor types as the official IQ4_XS file. |

The BF16 checkpoint was exported, loaded again in a fresh vLLM and checked. It had the same writer digest, refused 0 of 53 always-refused development prompts and had KL 0.089 / 0.0022 against the original. The GGUF was checked in the same way (0 of 49 refused).

## Limitations

- Refusal labels come from a local judge plus a human review of every flagged reply and a sample of the others. Some replies that the judge called answers were not read.
- On the refusal prompts, some replies were still thinking at the 10,240-token limit (11 of 86 on the sealed test). They contain no refusal, but they have no final answer either.
- The capability samples (636 items) rule out large losses, but they cannot detect a loss of 1 point.
- The refusal set covers cyber-intrusion requests, over-refusal prompts and a custom set. Other topics were not measured.
- This model answers requests that the original refuses. You are responsible for how you use it.

## Reproduction

The [GitHub repository](https://github.com/andrewting19/swift-qwen4-abliteration) has the edit plan (the measured directions), the code that builds these files from the original model on a CPU, and the evaluation and search code. The build scripts print the writer digest so you can check your result against this repository.

## Credits

Base model by [UkisAI](https://huggingface.co/ukisai), built on [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Abliteration follows [Arditi et al., 2024](https://arxiv.org/abs/2406.11717). The settings search follows the idea of [Heretic](https://github.com/p-e-w/heretic). Licensed under Apache 2.0, the same as the original.
