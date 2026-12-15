# Swift-Qwen4-35B-A3B abliteration

Code and method for [andrewting/Swift-Qwen4-35B-A3B-Abliterated](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated) (v2) and its [IQ4_XS GGUF](https://huggingface.co/andrewting/Swift-Qwen4-35B-A3B-Abliterated-GGUF). The model is an abliterated version of [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) at revision `b4be5d497ee6c2ac6312aa32f88fdfead364422e`.

The results, the comparison with other public versions and the limitations are in the [model card](release/MODEL_CARD.md).

## Make the release files yourself

You do not need a GPU for this. The edit plan in [artifacts/v012-plan.json](artifacts/v012-plan.json) holds the measured directions (one unit vector of 2,048 values for each of layers 10 to 39) and the edit weights. Follow [release/REPRODUCE.md](release/REPRODUCE.md). The scripts check the result against the published writer digest and file hash.

## Method in short

1. **Directions.** Read the residual input of every layer at the last prompt token for 684 harmful prompts (HarmBench without copyright, AdvBench) and 1,024 harmless prompts (Alpaca), with thinking on. Swift Qwen4 has four residual streams, so take their mean. The refusal direction of a layer is the unit vector of the difference of the two means. Code is in `src/swift4_abliteration/directions.py` and `adapters.py`.
2. **Edit.** For layers 10 to 39, remove the direction measured at the input of the next layer from every matrix that writes to the residual stream: `W' = W − r rᵀ W`. The writers are the attention output, the shared-expert down projection and all 256 routed-expert down projections (90 tensors). Code is in `src/swift4_abliteration/export_bf16.py`.
3. **Search.** A search over the edit settings, similar to Heretic, but each candidate is scored on full replies with thinking on. vLLM on one rented GPU keeps the model loaded and changes the writer weights in GPU memory for each candidate (`vllm_worker.py`, `vsearch.py`). The score counts refusals found by a local judge (`local_judges.py`) and adds penalties for KL divergence, capability loss and extra reasoning tokens.
4. **Evaluation.** Development, validation and sealed test splits of the refusal set. Capability on 636 items from MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval (`capabilities.py`). KL divergence on fixed public prefixes (`prefix_kl.py`, `vllm_worker.py`). The gates are in [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md).

## What is not here

The refusal prompts, the model replies, the judge labels and the custom prompt set are kept private. The evaluation code expects them in a private folder (see `configs/project.toml`) and prints only counts. The direction prompts come from public datasets (see `scripts/build_direction_set.py`).

Some parts of the evaluation depend on tools from earlier work that are not included. These are the KL engine and judge libraries used on the local GPU (`prefix_kl.py` loads `engine.so` and `local_judges.py` loads `decide.so`), the remote script of the older Betelgeuse search (`search.py` calls `cloud_remote.sh`, and `vsearch.py` on vLLM replaced it), the human review tools and the aggregate reports. On a rented GPU, `vllm_worker.py` measures KL without them. The release files themselves need none of these.

## Layout

| Path | Contents |
|---|---|
| `src/swift4_abliteration/` | Directions, edit, search, generation, judging, capability scoring, KL |
| `scripts/` | Entry points: GGUF conversion and check, uploads, rented VM setup, data set builders |
| `configs/` | Model revision, seeds, splits, token limits, judge settings |
| `artifacts/` | The edit plan and the tensor type list for the IQ4_XS file |
| `release/` | Model cards and reproduction steps |
| `docs/` | Acceptance gates and the refusal set definition |
| `tests/` | Tests with invented data |

## License

Apache 2.0, the same as the original model.
