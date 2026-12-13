"""Baseline: CLAP text embedding of the raw request vs cached audio window embeddings.

Compares query formulations (title / query / title+query) and window pooling
(max / mean / max+mean) on train with nDCG@10, then writes a train run and a test
submission for the best setting.

    python src/baseline_clap.py --model laion/larger_clap_general
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

import evaluate as E

ROOT = Path(__file__).resolve().parent.parent
DATA = E.DATA


def load_queries(split):
    return [json.loads(l) for l in open(DATA / split / "queries.jsonl")]


def query_text(q, mode):
    t, b = q["title"].strip(), " ".join(q["query"].split())
    return {"title": t, "query": b, "title+query": f"{t}. {b}"}[mode]


@torch.no_grad()
def embed_text(model, proc, texts, dev, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        t = proc(text=texts[i:i + bs], return_tensors="pt", padding=True, truncation=True)
        t = {k: v.to(dev) for k, v in t.items()}
        out.append(torch.nn.functional.normalize(model.get_text_features(**t).pooler_output.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def clip_scores(qemb, win_emb, clip_idx, n_clips, pool):
    """[Q, D] x [W, D] -> [Q, n_clips] pooled over each clip's windows."""
    s = qemb @ win_emb.T  # [Q, W]
    mx = np.full((len(qemb), n_clips), -np.inf, dtype=np.float32)
    np.maximum.at(mx.T, clip_idx, s.T)
    sm = np.zeros((len(qemb), n_clips), dtype=np.float32)
    np.add.at(sm.T, clip_idx, s.T)
    mean = sm / np.bincount(clip_idx, minlength=n_clips)
    return {"max": mx, "mean": mean, "max+mean": 0.5 * (mx + mean)}[pool]


def rank(scores, sound_ids, qids, k=10):
    top = np.argsort(-scores, axis=1)[:, :k]
    return {q: [sound_ids[j] for j in row] for q, row in zip(qids, top)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laion/larger_clap_general")
    a = ap.parse_args()
    tag = a.model.split("/")[-1]

    z = np.load(ROOT / "cache" / tag / "audio_windows.npz")
    win, cidx, sids = z["emb"].astype(np.float32), z["clip_idx"], list(z["sound_ids"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(a.model).to(dev).eval()
    proc = ClapProcessor.from_pretrained(a.model)

    qrels = E.load_qrels()
    train = [q for q in load_queries("train") if q["query_id"] in qrels]
    test = load_queries("test")

    results = {}
    for mode in ["title", "query", "title+query"]:
        qe = embed_text(model, proc, [query_text(q, mode) for q in train], dev)
        for pool in ["max", "mean", "max+mean"]:
            run = rank(clip_scores(qe, win, cidx, len(sids), pool), sids, [q["query_id"] for q in train])
            results[(mode, pool)] = E.evaluate(run, qrels)[0]
            print(f"{tag:28s} {mode:12s} {pool:9s} nDCG@10 = {results[(mode, pool)]:.4f}", flush=True)

    mode, pool = max(results, key=results.get)
    print(f"best: {mode} / {pool} = {results[(mode, pool)]:.4f}")
    for split, qs in [("train", train), ("test", test)]:
        qe = embed_text(model, proc, [query_text(q, mode) for q in qs], dev)
        run = rank(clip_scores(qe, win, cidx, len(sids), pool), sids, [q["query_id"] for q in qs])
        E.write_run(run, ROOT / "runs" / f"baseline_{tag}_{split}.csv")
    print("wrote runs/baseline_%s_{train,test}.csv" % tag)


if __name__ == "__main__":
    main()
