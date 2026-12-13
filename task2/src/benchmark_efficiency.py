"""Measures wall-clock time and peak GPU memory of every pipeline stage; results go to results/efficiency.json.

Model loading and one warm-up call are excluded from all timings. Corpus-side (indexing) stages are timed on a
random sample of videos (seed 0) and extrapolated linearly to the 3,193-video corpus. Online stages are timed on
test queries. Peak GPU memory is the maximum of nvidia-smi's total used memory during the stage minus the memory
in use before the stage's model was loaded (the script refuses to start if another process holds GPU memory).

Stages and environments:
  irie env (source env.sh):  python src/benchmark_efficiency.py --stage asr|embed
  .venv_vllm:                .venv_vllm/bin/python src/benchmark_efficiency.py --stage caption|rerank32|rerank64
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FEAT, ROOT, load_ids, load_queries  # noqa: E402

VID_DIR = os.path.join(ROOT, "data", "videos", "videos")
OUT = os.path.join(ROOT, "results", "efficiency.json")
N_CORPUS = 3193


def gpu_used():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    return int(o.split()[0])


def foreign_gpu_procs():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.split()
    return [p for p in o if p.strip()]


class Peak:
    """Polls nvidia-smi in a thread; .peak_mb() = max used memory minus the baseline taken at construction."""

    def __init__(self):
        self.base = gpu_used()
        self.mx = self.base
        self.run = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.run:
            self.mx = max(self.mx, gpu_used())
            time.sleep(0.2)

    def peak_mb(self):
        return self.mx - self.base

    def stop(self):
        self.run = False
        self.t.join()


def save(stage, rec):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    rec["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    rec["measured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    d[stage] = rec
    json.dump(d, open(OUT, "w"), indent=1)
    print(json.dumps({stage: rec}, indent=1))


def sample_videos(n):
    ids = load_ids()
    random.Random(0).shuffle(ids)
    return ids[:n]


# ------------------------------------------------------------------ stages
def stage_asr(n):
    from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio
    import asr as A

    vids = sample_videos(n + 1)
    pk = Peak()
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    pipe = BatchedInferencePipeline(model=model)

    def one(v):
        audio = decode_audio(os.path.join(VID_DIR, v + ".mp4"), sampling_rate=16000)
        segs, info = A.run(pipe, audio, "transcribe")
        if segs and info.language != "en":
            A.run(pipe, audio, "translate", language=info.language)
        return len(audio) / 16000

    one(vids[0])  # warm-up
    t0 = time.time()
    dur = sum(one(v) for v in vids[1:])
    el = time.time() - t0
    pk.stop()
    save("asr", {"model": "faster-whisper large-v3 fp16, batched, VAD, + translation if non-English",
                 "sample_videos": n, "sample_audio_s": round(dur, 1), "sample_time_s": round(el, 1),
                 "per_video_s": round(el / n, 3), "extrapolated_corpus_min": round(el / n * N_CORPUS / 60, 1),
                 "peak_gpu_mb": pk.peak_mb()})


def stage_embed(n_docs):
    import numpy as np
    import torch
    from rank_bm25 import BM25Okapi
    import retrieve as R
    from sentence_transformers import SentenceTransformer

    ids = load_ids()
    fields = R.build_fields(ids)
    rec = {}
    # BM25 index over the full corpus (CPU)
    t0 = time.time()
    bm25 = BM25Okapi([R.tok(t) or ["<empty>"] for t in fields["full"]])
    rec["bm25_index_full_corpus_s"] = round(time.time() - t0, 2)

    pk = Peak()
    model = SentenceTransformer("Qwen/Qwen3-Embedding-4B", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 2048
    torch.cuda.reset_peak_memory_stats()
    sample = random.Random(0).sample(range(len(ids)), n_docs)
    docs = [fields["full"][i] for i in sample] + [fields["caption"][i] for i in sample]
    model.encode(docs[:8], batch_size=8, normalize_embeddings=True)  # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    model.encode(docs, batch_size=8, normalize_embeddings=True)
    torch.cuda.synchronize()
    el = time.time() - t0
    rec.update({"doc_sample": n_docs, "doc_fields": "full + caption", "doc_time_s": round(el, 2),
                "extrapolated_corpus_min": round(el / n_docs * N_CORPUS / 60, 2)})

    # online: first stage for the 176 test queries, batched
    D = {f: np.load(os.path.join(FEAT, "emb", f"{f}_Qwen3-Embedding-4B.npy")) for f in ["full", "caption"]}
    qs = load_queries("test")
    nq = len(qs)
    model.encode([q["query"] for q in qs[:8]], prompt=f"Instruct: {R.TASK}\nQuery: ")  # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    Q = model.encode([q["query"] for q in qs], prompt=f"Instruct: {R.TASK}\nQuery: ", normalize_embeddings=True)
    torch.cuda.synchronize()
    t_q = time.time() - t0
    t0 = time.time()
    B = np.stack([bm25.get_scores(R.tok(q["query"])) for q in qs])
    t_bm = time.time() - t0
    t0 = time.time()
    M = R.zscore(Q @ D["full"].T) + R.zscore(Q @ D["caption"].T) + 0.3 * R.zscore(B)
    top = np.argsort(-M, axis=1)[:, :40]
    t_f = time.time() - t0
    pk.stop()
    rec.update({"queries": nq, "query_encode_ms": round(t_q / nq * 1000, 1), "bm25_ms": round(t_bm / nq * 1000, 1),
                "fusion_topk_ms": round(t_f / nq * 1000, 2), "peak_gpu_mb": pk.peak_mb(),
                "torch_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "index_bytes_fp32_per_field": int(D["full"].nbytes)})
    save("embed_and_first_stage", rec)


def make_llm(num_frames, max_len, max_seqs, util, mbt):
    from vllm import LLM
    return LLM(model="Qwen/Qwen3-VL-8B-Instruct-FP8", max_model_len=max_len, gpu_memory_utilization=util,
               max_num_batched_tokens=mbt, limit_mm_per_prompt={"video": 1, "image": 0},
               allowed_local_media_path=VID_DIR, media_io_kwargs={"video": {"num_frames": num_frames}},
               mm_processor_kwargs={"max_pixels": num_frames * 360 * 640, "num_frames": num_frames},
               max_num_seqs=max_seqs, enable_prefix_caching=True)


def stage_caption(n):
    from vllm import SamplingParams
    import caption as C

    vids = sample_videos(n + 4)
    pk = Peak()
    # same engine settings as src/caption.py (no max_num_batched_tokens there: vLLM default)
    from vllm import LLM
    llm = LLM(model="Qwen/Qwen3-VL-8B-Instruct-FP8", max_model_len=12288, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"video": 1, "image": 0}, allowed_local_media_path=VID_DIR,
              media_io_kwargs={"video": {"num_frames": 32}},
              mm_processor_kwargs={"max_pixels": 32 * 360 * 640, "num_frames": 32}, max_num_seqs=16)
    sp = SamplingParams(temperature=0.0, max_tokens=768, repetition_penalty=1.05, frequency_penalty=0.3)

    def conv(v):
        return [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "file://" + os.path.join(VID_DIR, v + ".mp4")}},
            {"type": "text", "text": C.build_prompt(v)}]}]

    llm.chat([conv(v) for v in vids[:4]], sp, use_tqdm=False)  # warm-up
    t0 = time.time()
    outs = llm.chat([conv(v) for v in vids[4:]], sp, use_tqdm=False)
    el = time.time() - t0
    pk.stop()
    gen = sum(len(o.outputs[0].token_ids) for o in outs)
    prm = sum(len(o.prompt_token_ids) for o in outs)
    save("caption", {"model": "Qwen3-VL-8B-Instruct-FP8, vLLM, 32 frames, greedy, max 768 tokens",
                     "sample_videos": n, "sample_time_s": round(el, 1), "per_video_s": round(el / n, 3),
                     "mean_prompt_tokens": round(prm / n), "mean_generated_tokens": round(gen / n),
                     "extrapolated_corpus_min": round(el / n * N_CORPUS / 60, 1), "peak_gpu_mb": pk.peak_mb(),
                     "gpu_memory_utilization_setting": 0.90})


def stage_rerank(frames, k, n_queries, cands_prefix):
    from vllm import SamplingParams
    import rerank_vlm as RV

    cands = json.load(open(os.path.join(FEAT, f"{cands_prefix}_test.json")))
    random.Random(0).shuffle(cands)
    warm, timed = cands[:1], cands[1: 1 + n_queries]
    max_len = 8192 if frames == 32 else 12288
    pk = Peak()
    llm = make_llm(frames, max_len, 8, 0.85, max_len)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    def convs(qs):
        out = []
        for q in qs:
            for v in q["cands"][:k]:
                out.append([{"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": "file://" + os.path.join(VID_DIR, v + ".mp4")}},
                    {"type": "text", "text": RV.transcript_block(v) + RV.QUESTION.format(q=q["query"])}]}])
        return out

    llm.chat(convs(warm), sp, use_tqdm=False)  # warm-up
    c = convs(timed)
    t0 = time.time()
    llm.chat(c, sp, use_tqdm=False)
    el = time.time() - t0
    pk.stop()
    save(f"rerank_{frames}f_k{k}", {
        "model": f"Qwen3-VL-8B-Instruct-FP8, vLLM, {frames} frames, 1 output token (Yes/No logprobs)",
        "queries": n_queries, "pairs": len(c), "time_s": round(el, 1), "per_pair_s": round(el / len(c), 3),
        "per_query_s": round(el / n_queries, 2), "peak_gpu_mb": pk.peak_mb(),
        "gpu_memory_utilization_setting": 0.85,
        "note": "queries processed one batch; full runs also share prefix-cache hits across queries"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["asr", "embed", "caption", "rerank32", "rerank64"])
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()
    if foreign_gpu_procs():
        sys.exit(f"GPU in use by {foreign_gpu_procs()}; not benchmarking")
    if args.stage == "asr":
        stage_asr(args.n or 60)
    elif args.stage == "embed":
        stage_embed(args.n or 200)
    elif args.stage == "caption":
        stage_caption(args.n or 64)
    elif args.stage == "rerank32":
        stage_rerank(32, 40, args.n or 8, "cands")
    elif args.stage == "rerank64":
        stage_rerank(64, 5, args.n or 16, "top5")


if __name__ == "__main__":
    main()
