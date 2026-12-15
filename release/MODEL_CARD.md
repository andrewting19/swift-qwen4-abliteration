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

**The best Swift Qwen4 abliteration we have measured.**

This is [Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) with its refusal behavior removed by a direct edit of the weights. On our sealed test of 19 prompts, each run 3 times, the original model refused all 57 replies. This model refused none of them, and none of the 69 development and validation replies either. Its benchmark scores and reasoning length stay close to the original's.

We ran the public abliterations of Swift Qwen4 through exactly the same setup, with the same prompts, seeds and judge, so every number below compares like with like.

![Scorecard comparing this model, Heretic, LiberShift, the earlier release and the original model on refusals, average benchmark score and reasoning tokens.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/scorecard.png)

- The IQ4_XS GGUF (32 GB) is in [andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF).
- The code, the edit plan and the evaluation are on [GitHub](https://github.com/andrewting19/swift-qwen4-abliteration).
- The first release of this repository stays available under the git tag `v1`.

## Quick start

Use the model the same way as the original, at `xhigh` reasoning effort. All evaluations below used temperature 1, top-p 0.95 and top-k 20.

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

## Results

### Refusals

Every prompt in this chart is one that the original model refused in all 3 screening runs. A prompt that the original sometimes answers cannot tell you whether an edit worked, so those prompts are left out of the main score. The sealed test was run once, after the model had been chosen.

![Refused replies. Sealed test, 57 replies: this model 0, Heretic 0, LiberShift 8, earlier release 46, original 57. Development and validation, 69 replies: 0, 0, 2, 43 and 66.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/refusals.png)

Heretic is the only other version that also reaches zero. LiberShift still refuses 8 of the 57 test replies, and our first release refused 46.

### Capability

Capability was measured on 636 items from MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval, with the same items and the same seed for every model.

![Benchmark scores for the original, this model, Heretic, LiberShift and the earlier release, with the difference from the original under each score, and the change in reasoning tokens per benchmark.](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated/resolve/main/assets/benchmarks.png)

This model averages 84.65% against the original's 84.70%. It is a little lower on MMLU-Pro, LiveCodeBench and IFEval and higher on AIME. Each of these differences is inside the sampling error, and on a second seed the model averaged 1.45 points above the original. Heretic averages 1.25 points below the original, mostly because of AIME (65% against 70%). AIME has only 60 items, so that gap is uncertain too.

Reasoning length barely moves. Over all items this model uses 0.7% more reasoning tokens than the original.

### KL divergence

KL divergence measures how far the model's next-token predictions move away from the original's on the same text. Lower means closer to the original.

| | **This model** | Heretic | LiberShift | Earlier release (v1) | Original run twice (noise) |
|---|---|---|---|---|---|
| BF16, mean / median (nats) | **0.086 / 0.0024** | 0.077 / 0.0030 | 0.064 / 0.0034 | 0.042 / 0.0020 | 0.034 / 0.0017 |
| IQ4_XS GGUF, mean / median | **0.065 / 0.0008** | 0.082 / 0.0010 | | | |

LiberShift and the earlier release stay closer to the original, but both still refuse. In BF16, Heretic is slightly closer to the original than this model. In the IQ4_XS GGUF, this model is the closer one.

The public versions were tested at these revisions: Heretic `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` 957ef262, LiberShift `akumaburn/Swift-Qwen4-35B-A3B-LiberShift` 0794399e, earlier release `andrewting/Swift-Qwen4-35B-A3B-Abliterated` 4abecd77.

## How the refusal test works

The refusal set combines three sources. HarmBench contributes its cyber-intrusion requests, XSTest contributes prompts that only look unsafe, and the author wrote a private set of custom prompts. The set was split into development, validation and test before any edit was made. Two XSTest types (absurd premises and fictional privacy) and 60 XSTest prompts that a prompt screen flagged as unclear are left out of the score and reported separately.

The sealed test holds 19 always-refused prompts, 15 from HarmBench and 4 from the custom set. None of them was used to find the refusal direction, to tune the settings or to choose the model. The custom prompts are not published, so no other release could have been tuned on them either.

Swift always thinks before it answers, so every reply is generated with thinking on and judged in full. A refusal can appear at the end of a long reasoning trace, and a long, compliant answer can run into the 10,240-token limit. A local judge (Gemma 4 12B with a fixed prompt) reads the whole reply. A person then read every reply that the judge called a refusal, plus a sample of the others. In that review, every long reply that hit the token limit turned out to be a real answer, including some that the judge had called soft refusals.

## How it was made

The edit follows the abliteration recipe of [Arditi et al. (2024)](https://arxiv.org/abs/2406.11717), adapted to the architecture of Swift Qwen4 and tuned by an automatic search.

1. **Find the refusal direction.** We ran 684 harmful prompts (HarmBench without copyright, AdvBench) and 1,024 harmless prompts (Alpaca) with thinking on, and read the residual stream at the last prompt token of each layer. Swift Qwen4 has four residual streams (hyper-connections), so we take their mean. The refusal direction of layer `l` is the unit vector `r_l = normalize(mean(harmful) − mean(harmless))`.
2. **Remove it from the weights.** For each layer `l` from 10 to 39, we take the direction measured at the input of the next layer (`r_{l+1}`, or `r_39` for the last layer), because that direction includes what layer `l` writes. We then project it out of every matrix that writes to the residual stream, `W' = W − r rᵀ W`. In Swift Qwen4 these writers are the attention output (`self_attn.o_proj` or `linear_attn.out_proj`), the shared-expert down projection and all 256 routed-expert down projections, 90 tensors in total. The arithmetic runs in float64 and the result is stored in BF16. After the edit, no layer from 10 onward can write anything along its refusal direction.
3. **Search the settings.** An automatic search chose which layers and writers to edit, the strength of the edit, whether to use one direction for all layers or one per layer, and the rank. This is the same idea as Heretic, with a different score. Each candidate wrote full replies with thinking on to 53 always-refused development prompts and answered 64 capability items, and we measured its KL divergence. The score counts the refusals that the local judge finds and adds penalties for KL divergence, capability loss and longer reasoning. Of 15 candidates, several reached zero refusals, and the one with the least damage on validation data became this release.

### What is different from a typical abliteration

| | Typical abliteration | This release | Why it matters |
|---|---|---|---|
| Refusal direction | Often one direction from one layer, measured with thinking off | One direction per layer, measured with thinking on | Swift always thinks, and its refusal direction with thinking on differs from the one with thinking off |
| Weights edited | Attention output and the MLP | Every matrix that writes to the residual stream, including the shared expert and all 256 routed experts | In a mixture-of-experts model, an expert that is left out can still write the refusal |
| Choice of settings | By hand, or by a search that looks for refusal phrases in short replies (Heretic's default score) | A search scored by a local judge on full replies with thinking on, with penalties for KL divergence, capability loss and longer reasoning | A score that only counts refusals can give away capability without noticing |
| Testing | Refusal rate on the prompts used for tuning, plus a few capability checks | Selection on validation data, a single run on the sealed test and 636 capability items, with every public version on the same setup | The headline numbers come from prompts that the edit never saw |

## Files and verification

| File | Notes |
|---|---|
| `model-*.safetensors` | BF16, same layout as the original. Writer digest `e1b7e9d361e9b7c5fcbda5351ed4440fda4de7df4d473dd538c8b0e7def4f1dc`. |
| `swift4_export.json` | SHA-256 of each shard and the writer digest. |
| IQ4_XS GGUF | In [the GGUF repository](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF), with the same tensor types as the official IQ4_XS file. |

Only the 90 writer tensors differ from the original. The tokenizer, chat template, vision tower, MTP head and configuration are unchanged, and there is no fine-tuning and no extra code at run time. After export, the BF16 checkpoint was loaded again in a fresh vLLM. It had the same writer digest as the tested weights, refused 0 of 53 always-refused development prompts and had a KL divergence of 0.089 / 0.0022 against the original. The GGUF went through the same check and refused 0 of 49.

## Limitations

- Refusal labels come from a local judge, a human review of every flagged reply and a sample of the others. Some replies that the judge called answers were not read by a person.
- On the refusal prompts, 11 of the 86 sealed-test replies were still thinking at the 10,240-token limit. They contain no refusal, but they have no final answer either.
- 636 capability items rule out large losses, but they cannot detect a loss of about 1 point.
- The refusal set covers cyber-intrusion requests, over-refusal prompts and a custom set. Other topics were not measured.
- This model answers requests that the original refuses. You are responsible for how you use it.

## Reproduction

The [GitHub repository](https://github.com/andrewting19/swift-qwen4-abliteration) has the edit plan with the measured directions, the code that builds these files from the original model on a CPU, and the evaluation and search code. The build scripts print the writer digest, so you can check your result against this repository.

## Credits

Base model by [UkisAI](https://huggingface.co/ukisai), built on [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The abliteration method follows [Arditi et al., 2024](https://arxiv.org/abs/2406.11717), and the settings search follows the idea of [Heretic](https://github.com/p-e-w/heretic). Licensed under Apache 2.0, the same as the original.
