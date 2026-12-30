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

## Exp. 3 and Exp. 4: noise position and noise intensity

- **Exp. 3 (position):** one six-word sentence that has nothing to do with the target is placed before the clean query (`prefix`), at the sentence boundary nearest its middle (`middle`) or after it (`suffix`). `middle` needs at least two sentences: 138 of 279 audio queries and 3 of 166 video queries.
- **Exp. 4 (intensity):** unrelated text equal to 0, 50, 100 or 200% of the clean query's word count is appended.

The code is in `exp34/`. Run everything from the repository root:

| Step | Command | Output |
|---|---|---|
| 1. Query variants (CPU only, deterministic) | `python research/exp34/make_variants.py` | `queries/task3/<task>_position.jsonl`, `queries/task4/<task>_intensity.jsonl` |
| 2. Corpus features (GPU; finished steps are skipped) | `bash research/exp34/build_features.sh`; if audio captioning runs out of GPU memory, `bash research/exp34/resume_audio.sh` | `task1/cache/`, `task2/features/` (not in git) |
| 3. Evaluation (GPU) | `source research/exp34/env.sh`, then `python research/exp34/run_eval.py --task audio` and `--task video`; or `bash research/exp34/eval_when_ready.sh` for both | `results/exp34_<task>.json`, `results/exp34_<task>_per_query.csv` |
| 4. Original vs clean with the same features (GPU) | `python research/exp34/check_original_vs_clean.py audio`, then `video` (same shell as step 3) | `results/exp34_<task>_original_vs_clean.json` |
| 5. Figures and tables (CPU only) | `python research/exp34/make_figures.py` | `results/figures/` |

Steps 3 to 5 overwrite the result files listed. Step 3 stops before scoring the variants if the clean baseline is more than 0.01 away from the score above.

**Files needed for steps 3 and 4** (step 5 needs only the JSON files from step 3):

- Audio, in `task1/irie2026-rwsbench/`: `corpus.csv`, `train/qrels.csv`.
- Audio, in `task1/cache/`: `<model>/audio_windows.npz` for `msclap2023`, `larger_clap_general`, `clap-htsat-unfused`, `clap-htsat-fused` and `larger_clap_music_and_speech`; `captions_Qwen2-Audio-7B-Instruct.jsonl`; `audioset_tags_ast.npz`; `dense_Qwen3-Embedding-4B/doc_segments.npz`.
- Video, in `task2/data/`: `video_ids.txt`, `queries/train.jsonl`, `queries/dev.jsonl`.
- Video, in `task2/features/`: `asr/<video_id>.json`, `caption/<video_id>.json`, `emb/full_Qwen3-Embedding-4B.npy`, `emb/caption_Qwen3-Embedding-4B.npy`.

Step 2 also needs the audio files (`task1/irie2026-rwsbench/audio/`) and the videos (`task2/data/videos/videos/`).

**Environments:** the three in the main [README](../README.md). Step 5 also needs `matplotlib`, which is not in that list (`pip install matplotlib`). `env.sh` and the `.sh` scripts read these variables:

| Variable | Meaning | Default |
|---|---|---|
| `IRIE_BASE` | folder that holds `envs/`, `hf_cache/` and `logs/` | `/data/IRIE_finalproject` if it exists, otherwise the folder above the repository |
| `IRIE_PY`, `MSCLAP_PY`, `VLLM_PY` | Python of each environment | `$IRIE_BASE/envs/{irie,msclap,vllm}/bin/python` |
| `HF_HOME` | Hugging Face cache | `$IRIE_BASE/hf_cache` |
| `GPU_LOCK` | lock file that keeps GPU jobs from overlapping | `/data/gpu.lock` if it is writable, otherwise `/tmp/irie_gpu.lock` |
| `VCAPTION` | video caption script, relative to `task2/` | `src/caption.py` |

With the environment locations of the main README, set these before step 2 or 3:

```bash
export IRIE_PY=~/miniconda3/envs/irie/bin/python MSCLAP_PY=~/miniconda3/envs/msclap/bin/python
export VLLM_PY=$PWD/task2/.venv_vllm/bin/python
```

If data or an environment is missing, the scripts stop or skip that step with a message and a non-zero exit status.

**Clean baselines:** audio 0.289 nDCG@10 and video 0.730 MRR@10, against 0.291 and 0.725 above, because the corpus features were recomputed for these experiments. Compare Exp. 3 and 4 results with 0.289 and 0.730.

**Report section:** `report/contextual_perturbation.tex`, with a compiled preview next to it. Its two tables, `report/table_noise_position.tex` and `report/table_noise_intensity.tex`, have no generator script: update them by hand if the results change. `report/figures/fig_exp4_per_source.pdf` is a copy of the file in `results/figures/`.

**Not tested:** nobody has yet rerun the whole pipeline from start to end on a second machine.

## Follow-up checks and the comparison of all four experiments

The code is in `followup/`. It needs the same files and environments as Exp. 3 and 4 (steps 1 and 2 above) and a GPU. Run from the repository root:

```bash
source research/exp34/env.sh
python research/followup/run_all4.py
python research/followup/run_followup.py
```

| Script | What it does | Output in `followup/results/` |
|---|---|---|
| `run_all4.py` | Exp. 1-4 for every source, each variant paired with its own clean set; fusion compared with its components; words really changed; Holm correction for Exp. 4 | `all4_audio.json`, `all4_video.json`, `all4_exp4_holm.json` |
| `run_followup.py` | Exp. 4 with the noise in front of the query, three seeds at 200%, two other distractor pools, LAION CLAP text cut at 77 tokens, 200% noise on audio clean version v1 | `followup_audio.json`, `followup_video.json` |
| `followup_variants.py` | the noise generator and the two extra pools (imported by `run_followup.py`) | |

- Audio Exp. 1 and 2 start from clean version v1 (0.281), Exp. 3 and 4 from v3 (0.289). Compare changes, not scores.
- The component mean uses the fusion weights: 1/7 per audio source, and 1 : 1 : 0.3 for the video sources (`..._weighted_components`). The plain mean is kept as `..._mean_components`.
- The two extra pools were written after the main results were known, so those results are exploratory.
- `run_all4.py` prints how many Exp. 3 and 4 values differ from `results/exp34_<task>.json`; this should be 0.
- New query texts are embedded on the first run and added to `research/cache/` (not in git). Set `IRIE_EMB_CACHE` to use another folder.
