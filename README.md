# IRIE 2026: Multimodal Retrieval

Code, reports and results for the IRIE 2026 (Fall) course competition:

| Folder | Contents | Metric | Our result |
|---|---|---|---|
| [`task1/`](task1/) | **Task 1, audio retrieval (RWS-Bench).** Rank 10 of 2,239 Freesound clips for a free-text forum request. | nDCG@10 | 0.346 out-of-fold on the 279 train queries |
| [`task2/`](task2/) | **Task 2, short-video retrieval.** Rank 10 of 3,193 short vertical videos for a remembered description. | MRR@10 | 0.900 on the 166 train + dev queries (0.894 out-of-fold) |
| [`research/`](research/) | **Research exploration.** Robustness of both retrievers under controlled query perturbations. This folder holds query cleaning, the baseline query sets and a fixed retriever per benchmark. | nDCG@10 / MRR@10 | see [`research/README.md`](research/README.md) |

All retrieval models are open-weight and run locally on one 24 GB GPU. No model APIs are used in the two retrieval systems.
In the research part, the query variants of Exp. 1 and 2 were written with ChatGPT (chat interface).
Each task folder has its own README with the pipeline, the commands and the expected numbers.
The final report (both tasks and the research part) is `final_report/report.pdf`. Earlier per-task drafts are `task1/report/report.pdf` and `task2/report/report.pdf`.

## What is not in this repository

These files are excluded (see `.gitignore`), so the repository holds only code, reports and results:

- **Competition data.**
  - Task 1 audio and queries: download from the Kaggle competition page and with `download_corpus.py`.
  - Task 2 videos and queries: download from the Kaggle competition page. The Task 2 rules forbid redistributing the videos.
- **Caches and features**, about 25 GB in total: audio window embeddings, clip captions, ASR transcripts, VLM descriptions, rerank scores and text-embedding caches. Every one can be regenerated with the scripts in each `src/` folder.
- **Model weights.** Hugging Face downloads them on first use (Qwen3-8B, Qwen3-Embedding-4B, Qwen3-VL-8B-Instruct-FP8, Qwen2-Audio-7B-Instruct, the LAION CLAP checkpoints, MS-CLAP 2023, AST and Whisper large-v3).

## Expected layout after downloading the data

```
task1/irie2026-rwsbench/        # Kaggle Task 1 files (corpus.csv, train/, test/, download_corpus.py)
task1/irie2026-rwsbench/audio/  # created by: python download_corpus.py
task1/cache/                    # created by the Task 1 scripts
task2/data/                     # Kaggle Task 2 files: queries/{train,dev,test}.jsonl, video_ids.txt
task2/data/videos/videos/       # <video_id>.mp4
task2/features/                 # created by the Task 2 scripts
```

## System requirements

| | Task 1 and Task 2 | Research part (Exp. 3, 4 and rescoring) |
|---|---|---|
| OS | Linux (vLLM needs Linux; exact version not recorded) | Ubuntu 24.04.5 LTS |
| GPU | 1 x NVIDIA RTX 4090 (24 GB) | 1 x NVIDIA RTX 3090 (24 GB), driver 595.99.02 |
| Python | 3.11 | 3.11.18 |
| CUDA | from the PyTorch wheels (12.4 for `irie`, 13.0 for `vllm`) | from the PyTorch wheels (12.4 for `irie` and `msclap`, 13.0 for `vllm`) |

The features take about 25 GB of disk, on top of the model weights and the competition data.

## How to run (overview)

1. Create the three environments below (`requirements/` lists the exact versions used on the RTX 3090 machine).
2. Download the competition data into the layout above.
3. Task 1: follow "Reproducing the final submission" in [`task1/README.md`](task1/README.md) (output: `task1/runs/ensemble_12models_adapt2_test.csv`).
4. Task 2: follow "Reproducing the final submission" in [`task2/README.md`](task2/README.md) (output: `task2/submissions/rerank_qwen3vl8b_k40_top5_f64.csv`).
5. Research part: follow [`research/README.md`](research/README.md). It needs the features of steps 3 and 4, or `research/exp34/build_features.sh`.

## Environments

Three Python environments are used, because the model libraries need incompatible versions.

| Name | Used for | Key packages (tested versions) |
|---|---|---|
| `irie` (conda, Python 3.11) | almost everything | torch 2.6.0+cu124, transformers 5.26, sentence-transformers 6.3, rank-bm25 0.2.2, faster-whisper 1.2.1, librosa 0.11, lightgbm 4.7, peft 0.22, scikit-learn 1.9, numpy 2.4 |
| `msclap` (conda) | MS-CLAP 2023 (Task 1 and research) | msclap 1.3.4, transformers 4.57, numpy 1.26 (msclap needs transformers < 5 and numpy < 2) |
| `task2/.venv_vllm` (venv) | Qwen3-VL captioning and reranking, Qwen3-8B query expansion (Task 2) | vllm 0.34, torch 2.14+cu130 |

```bash
conda create -n irie python=3.11 && conda activate irie
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=5" sentence-transformers rank-bm25 faster-whisper librosa soundfile \
            lightgbm peft accelerate scikit-learn scipy
conda create -n msclap python=3.11 && conda run -n msclap pip install msclap "numpy<2" "transformers<5" librosa
python -m venv task2/.venv_vllm && task2/.venv_vllm/bin/pip install vllm
```

The scripts call the `msclap` environment as `~/miniconda3/envs/msclap/bin/python`. Change that path if your conda lives elsewhere.
On Task 2, run `source task2/env.sh` first: it exposes the pip-installed CUDA libraries to faster-whisper (ctranslate2).
