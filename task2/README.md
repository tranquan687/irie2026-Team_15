# Task 2: Short-Video Retrieval

Given a one-sentence description of a short video someone remembers (21 words on average), rank the 10 most likely of 3,193 short vertical videos.
Each query has exactly one correct video, and the metric is MRR@10. See `overview.txt` and `report/report.pdf`.

| System (166 train + dev queries) | MRR@10 |
|---|---|
| Speech only: dense retrieval over Whisper transcripts | 0.288 |
| Dense retrieval over Qwen3-VL video descriptions | 0.672 |
| + description+transcript document and BM25 (first stage) | 0.729 |
| + Qwen3-VL Yes/No judge on the top 40 | 0.894 |
| + 64-frame second look at the top 5 (**final**) | **0.900** (0.894 out-of-fold) |

## Pipeline

1. **Describe once (corpus side).**
   - faster-whisper large-v3 transcribes every video and translates non-English speech to English.
   - Qwen3-VL-8B-Instruct-FP8 (vLLM) watches 32 frames plus the transcript and writes a structured description of about 300 words.
2. **First stage.** Each video has two documents: the description, and the description plus transcript. Both are embedded with Qwen3-Embedding-4B, and the second is also indexed with BM25. The score is `z(desc) + z(desc+transcript) + 0.3·z(BM25)`, and the top 40 go to the reranker.
3. **Verify on demand.** For each top-40 candidate, Qwen3-VL sees the video and the query and answers Yes or No. The final score is `log P(Yes) − log P(No) + 0.5·z(first stage)`.
4. **Second look.** The top 5 are judged again with 64 frames, and the two judgments are averaged.

Nothing is trained by gradient descent. Only the fusion weights, K = 40 and α = 0.5 were chosen on the labelled queries.

## Setup

```bash
cd task2
# Put the Kaggle files in data/: queries/{train,dev,test}.jsonl, video_ids.txt, videos/videos/<video_id>.mp4
source env.sh                     # irie env + CUDA libraries for faster-whisper
python -m venv .venv_vllm && .venv_vllm/bin/pip install vllm    # for the Qwen3-VL / Qwen3-8B steps
```

## Reproducing the final submission

```bash
source env.sh
VL=.venv_vllm/bin/python

# 1. Corpus side (run once): about 48 min of ASR and 52 min of captioning on one RTX 4090
python src/asr.py                                    # features/asr/<video_id>.json
$VL src/caption.py                                   # features/caption/<video_id>.json

# 2. First stage: evaluates the fusions and writes top-50 candidates to features/cands_<split>.json
python src/retrieve.py --dump full+cap+bm25 --k 50

# 3. VLM judge on the top 40 (about 16 s per query)
$VL src/rerank_vlm.py --splits dev,train,test --k 40
python src/fuse_rerank.py --k 40 --dump-top 5        # features/top5_<split>.json

# 4. 64-frame second pass on the top 5, then fusion -> submissions/rerank_qwen3vl8b_k40_top5_f64.csv
$VL src/rerank_vlm.py --cands top5 --k 5 --splits dev,train,test --num-frames 64 --max-model-len 12288 --tag f64
python src/fuse_rerank.py --k 40 --extra f64 --top-n 5 --submit

# 5. Every number in the report, with bootstrap CIs -> results/analysis.json
python src/analysis.py
```

The helper scripts `rerank_k.sh`, `run_pass2.sh`, `gpu_wait.sh` and `wait_gpu_and_rerank.sh` wait for a free GPU and run steps 3–4. `run_benchmark.sh` runs the efficiency benchmark (`results/efficiency.json`).

## Scripts

| Script | Purpose |
|---|---|
| `common.py` | Data loading, transcript and description cleaning, MRR@10 / recall, submission writer |
| `asr.py`, `baseline_asr.py` | Whisper ASR and the speech-only baseline |
| `caption.py` | Qwen3-VL video descriptions (vLLM) |
| `retrieve.py` | Dense + BM25 first stage over description and transcript fields |
| `expand_query.py` | HyDE-style query expansion with Qwen3-8B (tried, not used) |
| `rerank_vlm.py`, `fuse_rerank.py` | VLM Yes/No reranking and fusion with the first stage |
| `analysis.py` | Recomputes all report numbers, CV estimates and the error analysis |
| `benchmark_efficiency.py` | Timing and memory of every stage |
