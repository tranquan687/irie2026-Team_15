"""Compute and cache one CLAP model's query x clip score matrices (train + test).

Writes cache/<model_tag>/scores_<rewrite_tag>.npz with
    qids, sound_ids, and one z-scored [Q, n_clips] float32 matrix per representation
    (raw, cap_embmean, cap_scmean, cap_scmax, joined, tags, combo).
The ensemble script (src/ensemble.py) only reads these files, so models that need
another Python environment (e.g. MS-CLAP) just have to write the same format.

    python src/cache_scores.py --model laion/larger_clap_general
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RW = ROOT / "cache" / "rewrites_Qwen3-8B.jsonl"


def load_rewrites(path=DEFAULT_RW):
    rw = {}
    for l in open(path):
        o = json.loads(l)
        rw[o["query_id"]] = o
    return rw


def save_scores(tag, rw_path, embed_fn, win, cidx, sids):
    from baseline_clap import load_queries
    from retrieve_rewrites import build_scores_fn

    rw = load_rewrites(rw_path)
    qs = load_queries("train") + load_queries("test")
    S = build_scores_fn(qs, rw, embed_fn, win, cidx, len(sids))
    out = ROOT / "cache" / tag / f"scores_{Path(rw_path).stem.replace('rewrites_', '')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, qids=np.array([q["query_id"] for q in qs]), sound_ids=np.array(sids),
             **{k: v.astype(np.float32) for k, v in S.items()})
    print("saved", out)


def save_qemb(tag, rw_path, embed_fn):
    """Query text embeddings (raw / joined / caption-mean / tags) for the supervised adapter."""
    from baseline_clap import load_queries, query_text

    rw = load_rewrites(rw_path)
    qs = load_queries("train") + load_queries("test")
    caps = [rw[q["query_id"]]["captions"] or [q["title"]] for q in qs]
    E = {"raw": embed_fn([query_text(q, "title+query") for q in qs]),
         "joined": embed_fn([". ".join(c) + ". " + ", ".join(rw[q["query_id"]]["tags"]) for q, c in zip(qs, caps)]),
         "tags": embed_fn([", ".join(rw[q["query_id"]]["tags"]) or q["title"] for q in qs])}
    flat = [c for cs in caps for c in cs]
    owner = np.repeat(np.arange(len(caps)), [len(cs) for cs in caps])
    ce = embed_fn(flat)
    m = np.stack([ce[owner == i].mean(0) for i in range(len(caps))])
    E["cap_embmean"] = m / np.linalg.norm(m, axis=1, keepdims=True)
    out = ROOT / "cache" / tag / f"qemb_{Path(rw_path).stem.replace('rewrites_', '')}.npz"
    np.savez(out, qids=np.array([q["query_id"] for q in qs]), **{k: v.astype(np.float32) for k, v in E.items()})
    print("saved", out)


def main():
    import torch
    from transformers import ClapModel, ClapProcessor

    from baseline_clap import embed_text

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rewrites", default=str(DEFAULT_RW))
    ap.add_argument("--qemb", action="store_true", help="only save query embeddings")
    a = ap.parse_args()
    tag = a.model.split("/")[-1]
    z = np.load(ROOT / "cache" / tag / "audio_windows.npz")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(a.model).to(dev).eval()
    proc = ClapProcessor.from_pretrained(a.model)
    if a.qemb:
        return save_qemb(tag, a.rewrites, lambda t: embed_text(model, proc, t, dev))
    save_scores(tag, a.rewrites, lambda t: embed_text(model, proc, t, dev),
                z["emb"].astype(np.float32), z["clip_idx"], list(z["sound_ids"]))


if __name__ == "__main__":
    main()
