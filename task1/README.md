# Task 1: Audio Retrieval (RWS-Bench)

Given a free-text forum request for a sound (title + body, 70 words on average), rank the 10 best of 2,239 Freesound clips.
The metric is nDCG@10 with graded relevance 2/1/0, and unjudged clips count as 0. See `overview.txt` and `report/report.pdf`.

| System (279 train queries) | nDCG@10 |
|---|---|
| One CLAP model on the raw request | 0.192 |
| + Qwen3-8B query rewriting | 0.272 |
| + 5 CLAP models | 0.301 |
| + BM25 and dense retrieval over generated clip captions (7 sources) | 0.328 |
| + query-side adapter on each CLAP model (12 sources) | 0.343 |
| + rewrite views as augmentation, bagging (**final**) | **0.346** |

Every number from the rewriting row on is out-of-fold (5-fold cross-validation by query).

## Pipeline

1. **Query rewriting.** Qwen3-8B turns each request into 3–5 AudioCaps-style captions and 3–10 sound-event tags.
2. **Audio-side retrieval.** Five CLAP models (MS-CLAP 2023 and four LAION checkpoints) score cached audio window embeddings with max+mean pooling.
3. **Text-side retrieval.** BM25 and Qwen3-Embedding-4B search clip descriptions made of Qwen2-Audio captions and AST AudioSet tags.
4. **Adapter.** A residual linear query-side adapter is trained on top of each frozen CLAP model.
5. **Fusion.** Each source is z-scored. Its score is `0.3·raw + 0.7·rewritten`, and the final score is the equal-weight mean of the 12 sources.

## Setup

```bash
cd task1
# Put the Kaggle files in irie2026-rwsbench/ (corpus.csv, train/, test/, download_corpus.py), then:
(cd irie2026-rwsbench && python download_corpus.py)      # about 3.1 GB of mp3 into audio/
conda activate irie
```

Every script writes to `cache/` (score matrices and embeddings) or `runs/` (submission-format CSVs).
Most steps resume where they stopped if interrupted.

## Reproducing the final submission

```bash
MS=~/miniconda3/envs/msclap/bin/python
CLAPS="laion/larger_clap_general laion/larger_clap_music_and_speech laion/clap-htsat-unfused laion/clap-htsat-fused"

# 1. Corpus side (run once)
for m in $CLAPS; do python src/embed_audio_clap.py --model $m; done   # cache/<model>/audio_windows.npz
python src/caption_audio.py                                           # Qwen2-Audio clip captions
python src/tag_audioset.py                                            # AST AudioSet tags

# 2. Query rewriting with Qwen3-8B: the main rewrite plus 3 extra views used as adapter augmentation
python src/rewrite_queries.py
python src/rewrite_queries.py --samples 3 --tag sample3
python src/rewrite_queries.py --fewshot --tag fewshot
python src/rewrite_queries.py --think --tag think

# 3. Score matrices of the 7 zero-shot sources for each rewrite set (also builds MS-CLAP windows)
for t in Qwen3-8B Qwen3-8B-sample3 Qwen3-8B-fewshot Qwen3-8B-think; do bash src/eval_rewrites.sh $t; done

# 4. Query embeddings, then the adapters (5-fold out-of-fold on train, all train for test)
for t in Qwen3-8B Qwen3-8B-sample3 Qwen3-8B-fewshot Qwen3-8B-think; do
  for m in $CLAPS; do python src/cache_scores.py --model $m --rewrites cache/rewrites_$t.jsonl --qemb; done
  PYTHONPATH=src $MS src/msclap_scores.py --rewrites cache/rewrites_$t.jsonl --qemb
done
python src/adapter.py --all --views Qwen3-8B-sample3 Qwen3-8B-fewshot Qwen3-8B-think \
    --infer mean --seeds 5 --name adapt2

# 5. Fusion of the 12 sources -> runs/ensemble_12models_adapt2_{train,test}.csv
python src/ensemble.py --models msclap2023 larger_clap_general clap-htsat-unfused clap-htsat-fused \
    larger_clap_music_and_speech bm25 dense_Qwen3-Embedding-4B \
    msclap2023+adapt2 larger_clap_general+adapt2 clap-htsat-unfused+adapt2 clap-htsat-fused+adapt2 \
    larger_clap_music_and_speech+adapt2
python src/evaluate.py runs/ensemble_12models_adapt2_train.csv          # nDCG@10 on train
```

`runs/` already holds the train and test runs of every system in the report. The submitted file is `runs/ensemble_12models_adapt2_test.csv`.

## Scripts

| Script | Purpose |
|---|---|
| `evaluate.py` | Competition nDCG@10, with self-tests |
| `baseline_clap.py` | Zero-shot CLAP baseline: query formulations and window pooling |
| `embed_audio_clap.py`, `msclap_scores.py` | Audio window embeddings (LAION CLAP / MS-CLAP) and score matrices |
| `caption_audio.py`, `caption_af3.py`, `tag_audioset.py` | Clip captions (Qwen2-Audio, Audio Flamingo 3) and AST tags |
| `rewrite_queries.py`, `retrieve_rewrites.py`, `eval_rewrites.sh` | LLM query rewriting and its evaluation |
| `cache_scores.py`, `text_scores.py`, `dense_qemb.py` | Cached score matrices and query embeddings for each source |
| `adapter.py` | Supervised residual query-side adapter |
| `ensemble.py` | Source fusion with an out-of-fold raw/rewrite weight; writes runs |
| `rerank_audiollm.py`, `rerank_af3.py`, `rerank_text.py`, `finetune_reranker.py`, `ltr.py`, `first_stage_recall.py` | Rerankers and recall methods from the research section (negative results) |
| `error_analysis.py` | Failure types, unjudged-clip analysis, worst queries |
| `benchmark_efficiency.py` | Timing and memory of every stage → `results/efficiency.json` |
