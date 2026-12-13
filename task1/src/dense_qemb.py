"""Cache Qwen3-Embedding-4B embeddings for the supervised adapter (src/adapter.py).

    cache/dense_Qwen3-Embedding-4B/doc_segments.npz   clip caption-segment embeddings
        (emb, clip_idx, sound_ids): the "windows" of a text clip, docs as in src/text_scores.py
    cache/dense_Qwen3-Embedding-4B/qemb_<rw>.npz      query embeddings: raw / joined / tags /
        cap_embmean (instruction prompt as in src/text_scores.dense_scores)

    python src/dense_qemb.py --rewrites Qwen3-8B Qwen3-8B-sample3 Qwen3-8B-fewshot Qwen3-8B-think
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from baseline_clap import load_queries, query_text
from cache_scores import load_rewrites
from text_scores import clip_docs

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-Embedding-4B"
INSTR = "Given a request for a sound effect, retrieve descriptions of audio clips that match the requested sound"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrites", nargs="+", default=["Qwen3-8B"])
    a = ap.parse_args()
    out = ROOT / "cache" / f"dense_{MODEL.split('/')[-1]}"
    m = SentenceTransformer(MODEL, device="cuda", model_kwargs={"dtype": torch.float16})
    m.max_seq_length = 512
    import csv
    import evaluate as E
    sids = [r["sound_id"] for r in csv.DictReader(open(E.DATA / "corpus.csv"))]
    if not (out / "doc_segments.npz").exists():
        docs, _, _ = clip_docs(sids, ROOT / "cache" / "captions_Qwen2-Audio-7B-Instruct.jsonl")
        flat = [s for d in docs for s in d]
        owner = np.repeat(np.arange(len(docs)), [len(d) for d in docs])
        D = m.encode(flat, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.savez(out / "doc_segments.npz", emb=D.astype(np.float16), clip_idx=owner.astype(np.int32), sound_ids=np.array(sids))
        print("saved doc_segments", D.shape, flush=True)
    enc = lambda qs: m.encode(qs, batch_size=16, normalize_embeddings=True, show_progress_bar=False,
                              prompt=f"Instruct: {INSTR}\nQuery: ")
    qs = load_queries("train") + load_queries("test")
    raw = enc([query_text(q, "title+query") for q in qs])
    for rw_name in a.rewrites:
        rw = load_rewrites(ROOT / "cache" / f"rewrites_{rw_name}.jsonl")
        caps = [rw[q["query_id"]]["captions"] or [q["title"]] for q in qs]
        tags = [", ".join(rw[q["query_id"]]["tags"]) or q["title"] for q in qs]
        joined = enc([" ".join(c) + " Sound tags: " + t + "." for c, t in zip(caps, tags)])
        flat = [c for cs in caps for c in cs]
        owner = np.repeat(np.arange(len(caps)), [len(cs) for cs in caps])
        ce = enc(flat)
        cm = np.stack([ce[owner == i].mean(0) for i in range(len(caps))])
        cm /= np.linalg.norm(cm, axis=1, keepdims=True)
        np.savez(out / f"qemb_{rw_name}.npz", qids=np.array([q["query_id"] for q in qs]),
                 raw=raw.astype(np.float32), joined=joined.astype(np.float32), tags=enc(tags).astype(np.float32),
                 cap_embmean=cm.astype(np.float32))
        print("saved qemb", rw_name, flush=True)


if __name__ == "__main__":
    main()
