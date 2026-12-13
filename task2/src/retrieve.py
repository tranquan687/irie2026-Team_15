"""Step 2b: retrieval over ASR + VLM caption fields.

Computes per-field dense similarity (Qwen3-Embedding) and BM25 scores, then evaluates several
fusions on train and dev. Embeddings are cached in features/emb/<field>_<model>.npy.

Usage: python src/retrieve.py [--emb Qwen/Qwen3-Embedding-4B] [--submit METHOD]
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from common import FEAT, ROOT, asr_text, caption_text, evaluate, load_ids, load_queries, write_submission

STOP = set(
    "a an the and or of to in on at for with by from is are was were be been it its this that these those "
    "i you he she they we me him her them my your his their our who what which when where why how as "
    "but if so not no do does did has have had there here than then just about into out up down over "
    "one video clip".split()
)
QEXP_TAG = "qwen3_8b"
TASK = "Given a description of a short video someone remembers, retrieve the description of that video"


def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def zscore(S):
    """Row-wise standardisation so fields with different score ranges can be added."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)


def build_fields(ids):
    en, orig = zip(*(asr_text(v) for v in ids))
    cap = [caption_text(v) for v in ids]
    full = [c + ("\n\nSpeech transcript: " + e[:3000] if e else "") for c, e in zip(cap, en)]
    return {"asr_en": list(en), "asr_orig": list(orig), "caption": cap, "full": full}


class Scorer:
    def __init__(self, emb_name, ids, fields):
        from sentence_transformers import SentenceTransformer

        self.ids, self.fields = ids, fields
        self.model = SentenceTransformer(emb_name, model_kwargs={"torch_dtype": torch.float16})
        self.model.max_seq_length = 2048
        tag = emb_name.split("/")[-1]
        self.D, self.has = {}, {}
        for f, texts in fields.items():
            cache = os.path.join(FEAT, "emb", f"{f}_{tag}.npy")
            if os.path.exists(cache) and np.load(cache, mmap_mode="r").shape[0] == len(ids):
                self.D[f] = np.load(cache)
            else:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                self.D[f] = self.model.encode([t or "(empty)" for t in texts], batch_size=8,
                                              normalize_embeddings=True, show_progress_bar=True)
                np.save(cache, self.D[f])
            self.has[f] = np.array([bool(t) for t in texts])
        self.bm25 = BM25Okapi([tok(t) or ["<empty>"] for t in fields["full"]])

    def scores(self, queries):
        Q = self.model.encode([q["query"] for q in queries], prompt=f"Instruct: {TASK}\nQuery: ",
                              normalize_embeddings=True)
        out = {}
        for f, D in self.D.items():
            S = Q @ D.T
            S[:, ~self.has[f]] = S[:, self.has[f]].min() if self.has[f].any() else 0
            out[f] = S
        out["bm25"] = np.stack([self.bm25.get_scores(tok(q["query"])) for q in queries])

        # LLM query expansion (step 4), if available: expansion as an instructed query and as a document
        qexp_p = os.path.join(FEAT, f"qexp_{QEXP_TAG}.json")
        if os.path.exists(qexp_p):
            qexp = json.load(open(qexp_p))
            X = [qexp[q["query_id"]] for q in queries]
            Hq = self.model.encode(X, prompt=f"Instruct: {TASK}\nQuery: ", normalize_embeddings=True)
            Hd = self.model.encode(X, normalize_embeddings=True)  # doc-to-doc similarity
            for f in ["full", "caption"]:
                out[f"hq_{f}"] = Hq @ self.D[f].T
                out[f"hd_{f}"] = Hd @ self.D[f].T
            out["hbm25"] = np.stack([self.bm25.get_scores(tok(q["query"] + " " + x)) for q, x in zip(queries, X)])
        return out


def fuse(S, method):
    asr = np.maximum(S["asr_en"], S["asr_orig"])
    if method in S:
        return S[method]
    if method == "cap+asr":
        return zscore(S["caption"]) + 0.5 * zscore(asr)
    if method == "full+asr":
        return zscore(S["full"]) + 0.5 * zscore(asr)
    if method == "full+cap+asr":
        return zscore(S["full"]) + zscore(S["caption"]) + 0.5 * zscore(asr)
    if method == "full+cap+asr+bm25":
        return zscore(S["full"]) + zscore(S["caption"]) + 0.5 * zscore(asr) + 0.3 * zscore(S["bm25"])
    if method == "full+cap+bm25":  # best on train+dev grid search (step 2)
        return zscore(S["full"]) + zscore(S["caption"]) + 0.3 * zscore(S["bm25"])
    if method.startswith("hyde:"):  # hyde:w_hq,w_hd,w_hbm25 added on top of full+cap+bm25
        a, b, c = map(float, method[5:].split(","))
        base = zscore(S["full"]) + zscore(S["caption"]) + 0.3 * zscore(S["bm25"])
        return (base + a * (zscore(S["hq_full"]) + zscore(S["hq_caption"]))
                + b * (zscore(S["hd_full"]) + zscore(S["hd_caption"])) + c * zscore(S["hbm25"]))
    raise ValueError(method)


METHODS = ["bm25", "asr_en", "caption", "full", "cap+asr", "full+asr", "full+cap+asr", "full+cap+asr+bm25", "full+cap+bm25"]


def rank(M, ids, queries, k=100):
    return {q["query_id"]: [ids[j] for j in np.argsort(-M[i])[:k]] for i, q in enumerate(queries)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="Qwen/Qwen3-Embedding-4B")
    ap.add_argument("--submit", default="")
    ap.add_argument("--dump", default="", help="fusion method whose top-k candidates are saved")
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()

    ids = load_ids()
    fields = build_fields(ids)
    print({f: sum(bool(t) for t in v) for f, v in fields.items()})
    sc = Scorer(args.emb, ids, fields)

    for split in ["train", "dev"]:
        qs = load_queries(split)
        S = sc.scores(qs)
        print(f"== {split} ({len(qs)})")
        for m in METHODS:
            print(f"  {m:18s}", evaluate(rank(fuse(S, m), ids, qs), qs))

    if args.submit:
        qs = load_queries("test")
        R = rank(fuse(sc.scores(qs), args.submit), ids, qs)
        p = os.path.join(ROOT, "submissions", f"{args.submit.replace('+', '_')}.csv")
        write_submission(R, qs, p)
        print("wrote", p)

    if args.dump:  # first-stage candidates for the reranker
        for split in ["train", "dev", "test"]:
            qs = load_queries(split)
            M = fuse(sc.scores(qs), args.dump)
            out = []
            for i, q in enumerate(qs):
                top = np.argsort(-M[i])[: args.k]
                out.append({**q, "cands": [ids[j] for j in top], "scores": [float(M[i, j]) for j in top]})
            p = os.path.join(FEAT, f"cands_{split}.json")
            json.dump(out, open(p, "w"))
            print("wrote", p)


if __name__ == "__main__":
    main()
