"""Step 1b: ASR-only retrieval baseline (BM25 + dense embedding, fused with RRF).

Usage: python src/baseline_asr.py [--emb Qwen/Qwen3-Embedding-4B] [--submit]
Caches document embeddings in features/emb/.
"""
import argparse
import os
import re

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from common import FEAT, ROOT, asr_text, evaluate, load_ids, load_queries, write_submission

STOP = set(
    "a an the and or of to in on at for with by from is are was were be been it its this that these those "
    "i you he she they we me him her them my your his their our who what which when where why how as "
    "but if so not no do does did has have had there here than then just about into out up down over "
    "one video clip".split()
)
TASK = "Given a description of a short video someone remembers, retrieve the transcript of that video"


def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def rrf(rank_lists, k=60, weights=None):
    weights = weights or [1.0] * len(rank_lists)
    sc = {}
    for w, rl in zip(weights, rank_lists):
        for r, v in enumerate(rl):
            sc[v] = sc.get(v, 0.0) + w / (k + r + 1)
    return sorted(sc, key=sc.get, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="Qwen/Qwen3-Embedding-4B")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()

    ids = load_ids()
    en, orig = zip(*(asr_text(v) for v in ids))
    n_speech = sum(bool(t) for t in en)
    print(f"{len(ids)} videos, {n_speech} with usable speech")

    # ---- BM25 on English text ----
    bm25 = BM25Okapi([tok(t) or ["<empty>"] for t in en])

    # ---- dense: English text + original-language text, take max ----
    name = args.emb.split("/")[-1]
    cache = os.path.join(FEAT, "emb", f"asr_{name}.npz")
    model = SentenceTransformer(args.emb, model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 1024
    if os.path.exists(cache):
        z = np.load(cache)
        D_en, D_or = z["en"], z["orig"]
    else:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        enc = lambda xs: model.encode([x or "(no speech)" for x in xs], batch_size=16,
                                      normalize_embeddings=True, show_progress_bar=True)
        D_en, D_or = enc(en), enc(orig)
        np.savez(cache, en=D_en, orig=D_or)
    has = np.array([bool(t) for t in en])

    def rank_all(queries):
        Q = model.encode([q["query"] for q in queries], prompt=f"Instruct: {TASK}\nQuery: ",
                         normalize_embeddings=True)
        S = np.maximum(Q @ D_en.T, Q @ D_or.T)
        S[:, ~has] = -1  # videos without speech go to the bottom of the dense list
        out = {}
        for i, q in enumerate(queries):
            b = bm25.get_scores(tok(q["query"]))
            r_bm = [ids[j] for j in np.argsort(-b)[:200]]
            r_de = [ids[j] for j in np.argsort(-S[i])[:200]]
            out[q["query_id"]] = {"bm25": r_bm, "dense": r_de, "rrf": rrf([r_bm, r_de])}
        return out

    for split in ["train", "dev"]:
        qs = load_queries(split)
        R = rank_all(qs)
        print(f"== {split} ({len(qs)})")
        for m in ["bm25", "dense", "rrf"]:
            print(f"  {m:6s}", evaluate({k: v[m] for k, v in R.items()}, qs))

    if args.submit:
        qs = load_queries("test")
        R = rank_all(qs)
        os.makedirs(os.path.join(ROOT, "submissions"), exist_ok=True)
        p = os.path.join(ROOT, "submissions", "asr_dense.csv")
        write_submission({k: v["dense"] for k, v in R.items()}, qs, p)
        print("wrote", p)


if __name__ == "__main__":
    main()
