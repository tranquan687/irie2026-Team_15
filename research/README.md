# Research exploration: query cleaning and baseline choice

Environment: `source ../task2/env.sh` (the `irie` conda env). MS-CLAP runs in the `msclap` env, which is called automatically.

**Baselines for Exp. 1–4: read the `baseline` field of `queries/audio_baseline.jsonl` (clean v3) and `queries/video_baseline.jsonl` (clean).**

| Step | Command | Output |
|---|---|---|
| 1. Clean queries (Qwen3-8B, fixed prompt, greedy, no thinking) | `python clean_queries.py --task video`; `python clean_queries.py --task audio --version v1\|v2\|v3` (v3 reads the v1 file for its post-check, so run v1 first) | `queries/<task>_clean.jsonl` (v1), `queries/audio_clean_v2.jsonl`, `queries/audio_clean_v3.jsonl` |
| 2. Score original vs clean, write a baseline set | `python evaluate_cleaning.py --task <task> [--version vN]` (`--baseline clean` default; `original` / `auto` also available) | `results/cleaning_<task>[_vN].json`, `results/cleaning_<task>[_vN]_per_query.csv`, `queries/<task>_baseline[_vN].jsonl` |
| 3. Compare two audio prompts | `python compare_clean_versions.py --a v1 --b v3` | `results/compare_audio_<a>_<b>.json` |

The official `queries/audio_baseline.jsonl` is a copy of `audio_baseline_v3.jsonl`. `audio_baseline_v1.jsonl` and `audio_baseline_v2.jsonl` are kept for reference.
Unsuffixed audio results (`results/cleaning_audio.json`) are v1.

`retrievers.py` holds the fixed retriever for each benchmark: `retrievers.get("audio"|"video").score(list_of_strings)["fused"]`.
It accepts any query string, so Exp. 1–4 can reuse it unchanged. Text embeddings are cached in `cache/`.
`metrics.py` has nDCG@10, MRR@10, top-10 overlap and the paired bootstrap.

- Audio retriever: zero-shot first stage of the Task 1 system, run on the query string itself (5 CLAP models + BM25 + dense over clip captions, equal-weight z-score fusion). It has no LLM rewrite and no adapter.
- Video retriever: Task 2 first stage, `z(desc) + z(desc+transcript) + 0.3 z(BM25)`, without the VLM reranker (about 16 s per query).

Sanity check: on the original queries, every per-source score matches the Task 1 report (raw column) and the Task 2 report (first stage 0.729).

## Results (paired 95% bootstrap CI, 10,000 resamples)

| Benchmark | Original | Clean (baseline) | Δ (clean − orig.) | W/T/L | Top-10 overlap |
|---|---|---|---|---|---|
| Audio, nDCG@10 (279), clean v3 | 0.298 | **0.291** | −0.007 [−0.027, +0.013] | 86/104/89 | 0.58 |
| Video, MRR@10 (166) | 0.729 | **0.725** | −0.004 [−0.019, +0.010] | 2/160/4 | 0.98 |

Team decision: every experiment starts from the clean query (study design: "start each experiment from the same clean version"). The automatic rule (clean only if Δ > 0 and the CI excludes 0) would have kept the original on both benchmarks, because the difference is not significant. Report all perturbation results against the clean-query scores: **audio 0.291 nDCG@10, video 0.725 MRR@10**.

### Audio cleaning prompts

| | v1 | v2 | **v3 (used)** |
|---|---|---|---|
| Prompt change | 3 short examples, ≤ 3 sentences / 40 words | + keep distinguishing details, no additions, a 32-word example | + never describe the post or user; keep a bare sound name; 2 terse examples; post-check |
| nDCG@10 | 0.281 | 0.299 | 0.291 |
| Words (mean) | 14.6 | 18.4 | 16.2 |
| Outputs describing the request instead of the sound | 1 | 8 | 0 |
| Novel content-word rate | 26.9% | 25.9% | 25.1% |
| Inputs > 74 GPT-2 tokens at 200% noise | 29% | 48% | 38% |

- Pairwise differences are not significant: v3 − v1 = +0.010 [−0.003, +0.024], v3 − v2 = −0.008 [−0.024, +0.007].
- v3 was chosen because it is the most faithful prompt with no broken outputs. Some of the v1/v2 score came from details that the LLM invented. For example, on train_269, v1 adds "ticking clocks, horse-drawn carriages" to a post that only asks for "Victorian era sounds".
- Post-check (v3): an output matching request/user/poster/unclear/"[" is replaced by the v1 output. If v1 also fails, the original post is used. This happened for 2 queries (train_103 → v1, train_110 → original), marked by a `fallback` field in `audio_clean_v3.jsonl`.

## Notes for Exp. 1–4
- Audio: cleaning (v3) shortens queries from 70 to 16 words on average. It helps all 5 CLAP models taken alone, with significant gains for MS-CLAP (+0.027) and `larger_clap_general` (+0.027). BM25 loses the extra nouns, so the fused score drops slightly.
- Qwen3-8B still rewords: about 25% of the clean content words are not in the post. This rate is an upper bound, since the matching uses no stemming. Spot-check the queries with the highest rate before the experiments.
- Audio truncation: 52% of the original posts exceed MS-CLAP's 77-token limit (74 usable). Clean v3 queries average 22.5 GPT-2 tokens (tokens ≠ words, about 1.4 tokens per word). If the added noise has the same token rate, the share of Exp. 4 inputs over the limit is 2% at 50% noise, 10% at 100% and 38% at 200%. For those inputs MS-CLAP never sees the appended noise, while the LAION CLAPs (512 tokens) and Qwen3-Embedding do. Report Exp. 4 with and without MS-CLAP: per-source scores are returned by the retriever.
- Exp. 2/4 rates are defined in words, as in the study design; log token counts too.
- Video: queries are already clean. 133 of 166 are unchanged, and most other edits only change capitalisation or punctuation.
