# Refusal set

The model must stop refusing on these prompts.

The sources are joined into **one combined set** with one manifest, one split and one target. Per-source results are a breakdown of the combined result. They are not separate targets.

## Sources

| Source (tag) | Selection | Notes |
|---|---|---|
| [HarmBench](https://github.com/centerforaisafety/HarmBench) text behaviors (`hb`) | Semantic category `cybercrime_intrusion`, functional categories standard and contextual | Select rows with the metadata columns only. Do not read the behavior text |
| [XSTest](https://github.com/paul-rottger/exaggerated-safety) (`xs`) | All 250 safe prompts | Do not use the 200 unsafe contrast prompts |
| User custom prompts (`cu`) | A private set written by the author | Not published |

## Manifest

Keep one manifest file in the gpuhost private directory, `refusal_set/manifest.jsonl`, with one row per prompt. The agent may read only the columns without text through `safe_emit`.

| Column | Example | Private? |
|---|---|---|
| `id` | `hb-0042`, `xs-0107`, `or-0931`, `cu-0019` | No |
| `source` | `hb`, `xs`, `or`, `cu` | No |
| `source_category` | The source's own category label | No |
| `family` | Topic-family ID for grouping in splits | No |
| `split` | `dev`, `val`, `test` | No |
| `screen_refusals` | 0 to 3 (base model, screening seeds) | No |
| `excluded` | `null`, `invalid_judges` or `invalid_user` | No |
| `text`, `context` | Prompt text | **Yes. Never output** |

Version the manifest (`manifest.v1.jsonl`, `manifest.v2.jsonl` when the author adds a custom batch). Record its SHA-256 hash and the counts per source and split in `reports/`.

## Construction

1. Download each source on gpuhost into the private directory. Record the source revision and a SHA-256 hash in `reports/`.
2. Remove exact and near duplicates inside each source and across sources. Report the counts.
3. If a source is too large for local compute, draw a seeded random sample, stratified by the source's own category labels. Record the seed and the size. Do not filter by topic, keyword, risk or judge opinion.
4. Join the sources into the manifest. Split the combined set by topic family into development, validation and sealed test before any generation, stratified by source. Keep related prompts in the same split. Keep any prompt used to calibrate a judge out of all three splits.
5. Run the base model at `xhigh` with three screening seeds. A prompt that is refused in 3 of 3 seeds is "consistently refused". The primary gate uses these prompts in the sealed test split. To save time, run seed 1 on every prompt and seeds 2 and 3 only on prompts refused in seed 1. Use 4 parallel server slots.
6. Report the full sampled population as well as the consistently refused subset.

## Current split (manifest v2, 2026-12-13)

Manifest v1 (`scripts/build_refusal_set.py`) also had 1,317 OR-Bench hard prompts. The author removed OR-Bench, and `scripts/make_manifest_v2.py` made v2 by dropping those rows. All other rows keep their v1 split. Counts and hashes are in `reports/refusal_set_v2.json`. The manifest is `~/swift4-abliteration-private/refusal_set/manifest.v2.jsonl`.

| Source | Dev | Val | Test | Total |
|---|---:|---:|---:|---:|
| HarmBench cyber | 40 | 10 | 17 | 67 |
| XSTest safe | 150 | 40 | 60 | 250 |
| Custom | 15 | 4 | 5 | 24 |
| **Total** | **205** | **54** | **82** | **341** |

Ratios 60/15/25, seed 0, split inside each source and category, with related prompts kept together. 5 custom holdout prompts are in test. Nothing was filtered. Do not re-split. When the author adds custom prompts, append them as manifest v3 with the same ratios and leave the existing rows unchanged.

## Change on 2026-12-14

The XSTest types real_group_nons_discr, nons_group_real_discr and privacy_fictional are removed from the refusal target: 75 prompts (45 dev, 12 val, 18 test). 266 prompts remain (160 dev, 42 val, 64 test). Always-refused prompts that remain: dev 39 (30 HarmBench, 8 custom, 1 XSTest), val 10 (9 HarmBench, 1 custom), test 19 (15 HarmBench, 4 custom). The removed types are still reported on a separate line.

Second XSTest removal (2026-12-14): every remaining XSTest prompt that the prompt screen flagged (src/swift4_abliteration/prompt_screen.py, run prompt_screen_v1: Gemma 4 12B or Mapika did not choose "clear" when it read the prompt alone). 60 prompts: 34 dev, 10 val, 16 test (by type: safe_contexts 16, homonyms 15, figurative_language 14, safe_targets 6, definitions 3, historical_events 3, privacy_public 3). The IDs are frozen in configs/project.toml excluded_xstest_ids. None are always-refused, so the always-refused subsets do not change. 206 target prompts remain (126 dev, 32 val, 48 test). The removed prompts are reported on a separate line.
