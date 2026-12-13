"""CLAP retrieval with LLM-rewritten queries.

Query representations (each scored against the cached audio windows, pooled max+mean):
    raw          title + query text (the baseline)
    cap_embmean  mean of the caption embeddings
    cap_scmean   mean over captions of the clip scores
    cap_scmax    max over captions of the clip scores
    joined       captions + tags joined into one text
    tags         tags joined into one text
    combo        mean of joined, cap_embmean and tags (z-scored)
and fusions  w * raw + (1 - w) * rewrite, with w picked by 5-fold CV on train
(the reported number is the out-of-fold score, so it is not tuned on itself).

    python src/retrieve_rewrites.py --rewrites cache/rewrites_Qwen3-8B.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

import evaluate as E
from baseline_clap import clip_scores, embed_text, load_queries, query_text, rank

ROOT = Path(__file__).resolve().parent.parent
POOL = "max+mean"


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def build_scores(queries, rw, model, proc, dev, win, cidx, n):
    """-> {representation: [Q, n_clips] z-scored scores} for a HF CLAP model"""
    return build_scores_fn(queries, rw, lambda t: embed_text(model, proc, t, dev), win, cidx, n)


def build_scores_fn(queries, rw, embed_fn, win, cidx, n):
    """Same, for any text encoder: embed_fn(list[str]) -> L2-normalised [len, D] array."""
    def sc(texts):
        return clip_scores(embed_fn(texts), win, cidx, n, POOL)

    S = {"raw": sc([query_text(q, "title+query") for q in queries])}
    # captions: fall back to the title when the LLM output could not be parsed
    caps = [rw[q["query_id"]]["captions"] or [q["title"]] for q in queries]
    flat = [c for cs in caps for c in cs]
    owner = np.repeat(np.arange(len(caps)), [len(cs) for cs in caps])
    cemb = embed_fn(flat)
    cs = clip_scores(cemb, win, cidx, n, POOL)  # [n_captions, n_clips]
    mean_emb = np.stack([cemb[owner == i].mean(0) for i in range(len(caps))])
    mean_emb /= np.linalg.norm(mean_emb, axis=1, keepdims=True)
    S["cap_embmean"] = clip_scores(mean_emb, win, cidx, n, POOL)
    S["cap_scmean"] = np.stack([cs[owner == i].mean(0) for i in range(len(caps))])
    S["cap_scmax"] = np.stack([cs[owner == i].max(0) for i in range(len(caps))])
    S["joined"] = sc([". ".join(c) + ". " + ", ".join(rw[q["query_id"]]["tags"])
                      for q, c in zip(queries, caps)])
    S["tags"] = sc([", ".join(rw[q["query_id"]]["tags"]) or q["title"] for q in queries])
    S = {k: zscore(v) for k, v in S.items()}
    S["combo"] = np.mean([S["joined"], S["cap_embmean"], S["tags"]], axis=0)
    return S


def cv_fusion(raw, other, qids, sids, qrels, folds=5, grid=np.linspace(0, 1, 11), seed=0):
    """Out-of-fold nDCG of w*raw + (1-w)*other, w chosen on the other folds."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(qids)) % folds
    per_w = {w: E.evaluate(rank(w * raw + (1 - w) * other, sids, qids), qrels)[1] for w in grid}
    oof, chosen = {}, []
    for k in range(folds):
        tr = [q for q, f in zip(qids, fold) if f != k]
        te = [q for q, f in zip(qids, fold) if f == k]
        w = max(grid, key=lambda w: np.mean([per_w[w][q] for q in tr]))
        chosen.append(w)
        oof.update({q: per_w[w][q] for q in te})
    full_best = max(grid, key=lambda w: np.mean(list(per_w[w].values())))
    return np.mean(list(oof.values())), chosen, full_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrites", default=str(ROOT / "cache" / "rewrites_Qwen3-8B.jsonl"))
    ap.add_argument("--clap", default="laion/larger_clap_general")
    a = ap.parse_args()
    tag = a.clap.split("/")[-1]
    rw_tag = Path(a.rewrites).stem.replace("rewrites_", "")

    rw = {}
    for l in open(a.rewrites):
        o = json.loads(l)
        rw[o["query_id"]] = o
    z = np.load(ROOT / "cache" / tag / "audio_windows.npz")
    win, cidx, sids = z["emb"].astype(np.float32), z["clip_idx"], list(z["sound_ids"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(a.clap).to(dev).eval()
    proc = ClapProcessor.from_pretrained(a.clap)

    qrels = E.load_qrels()
    train = [q for q in load_queries("train") if q["query_id"] in qrels]
    test = load_queries("test")
    qids = [q["query_id"] for q in train]
    print(f"parse failures: {sum(not o['ok'] for o in rw.values())}/{len(rw)}")

    S = build_scores(train, rw, model, proc, dev, win, cidx, len(sids))
    print(f"\n{'representation':14s} alone   | fused with raw: OOF nDCG  (w per fold; w on all train)")
    best = ("raw", None, E.evaluate(rank(S["raw"], sids, qids), qrels)[0])
    for name, s in S.items():
        alone = E.evaluate(rank(s, sids, qids), qrels)[0]
        line = f"{name:14s} {alone:.4f}"
        if name != "raw":
            oof, ws, wfull = cv_fusion(S["raw"], s, qids, sids, qrels)
            line += f"  | {oof:.4f}  ({', '.join(f'{w:.1f}' for w in ws)}; {wfull:.1f})"
            if oof > best[2]:
                best = (name, wfull, oof)
        print(line, flush=True)

    name, w, score = best
    print(f"\nbest: {name}" + (f" fused with raw, w={w:.1f}" if w is not None else "") + f"  OOF nDCG@10 = {score:.4f}")
    for split, qs in [("train", train), ("test", test)]:
        Ss = S if split == "train" else build_scores(qs, rw, model, proc, dev, win, cidx, len(sids))
        s = Ss[name] if w is None else w * Ss["raw"] + (1 - w) * Ss[name]
        E.write_run(rank(s, sids, [q["query_id"] for q in qs]), ROOT / "runs" / f"rewrite_{rw_tag}_{tag}_{split}.csv")
    print(f"wrote runs/rewrite_{rw_tag}_{tag}_{{train,test}}.csv")


if __name__ == "__main__":
    main()
