"""Rerank the ensemble's top-K with a text cross-encoder (Qwen3-Reranker).

Query side: title + request (truncated) + the LLM-rewritten captions.
Clip side:  the clip's Qwen2-Audio captions (all segments) + its top AudioSet tags.
Score: P("yes") from Qwen3-Reranker's yes/no judgement (its documented usage).
Pair scores are cached in cache/rerank_<model>.jsonl (resumable).

Fusion as in src/rerank_audiollm.py: inside the top-K,
(1 - lam) * z(first stage) + lam * z(reranker), lam picked by 5-fold CV (OOF reported).

    python src/rerank_text.py --score       # score all candidate pairs
    python src/rerank_text.py               # fuse, evaluate, write runs
    python src/rerank_text.py [--score] --first prfgraph --k 50   # audio PRF + kNN first stage
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import evaluate as E
from first_stage_recall import KINDS
from baseline_clap import load_queries
from cache_scores import load_rewrites
import rerank_audiollm
from rerank_audiollm import K, fuse
from text_scores import clip_docs

ROOT = Path(__file__).resolve().parent.parent
INSTRUCT = ("Given a request for a sound effect, judge whether the audio clip described in the "
            "Document is the requested sound")
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".')


def query_text(q, rw):
    body = " ".join(q["query"].split())
    if len(body) > 1200:
        body = body[:1200] + " ..."
    caps = " ".join(rw[q["query_id"]]["captions"])
    return f"Title: {q['title'].strip()}\nRequest: {body}\nIn short, the wanted sound: {caps}"


def doc_texts(sids):
    docs, _, _ = clip_docs(sids, ROOT / "cache" / "captions_Qwen2-Audio-7B-Instruct.jsonl")
    out = []
    for segs in docs:
        caps = [s.split(" Sound tags: ")[0] for s in segs]
        tags = segs[0].split(" Sound tags: ")[-1]
        out.append(f"Audio description: {' '.join(caps)}\nSound tags: {tags}")
    return out


def cache_path(model):
    return ROOT / "cache" / f"rerank_{model.split('/')[-1]}.jsonl"


def score_pairs(model_name, batch, k, first="base"):
    from first_stage_recall import get_first_stage
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rw = load_rewrites()
    qs = {q["query_id"]: q for q in load_queries("train") + load_queries("test")}
    qids, sids, s = get_first_stage(first)
    cand = np.argsort(-s, 1)[:, :k]
    docs = dict(zip(sids, doc_texts(sids)))
    out = cache_path(model_name)
    done = {(o["qid"], o["sid"]) for o in map(json.loads, open(out))} if out.exists() else set()
    pairs = [(q, sids[j]) for qi, q in enumerate(qids) for j in cand[qi] if (q, sids[j]) not in done]
    print(f"{len(done)} pairs done, {len(pairs)} to go", flush=True)

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda").eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    prefix = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def text(q, sid):
        return f"{prefix}<Instruct>: {INSTRUCT}\n<Query>: {query_text(qs[q], rw)}\n<Document>: {docs[sid]}{suffix}"

    with open(out, "a") as f:
        for b in range(0, len(pairs), batch):
            pb = pairs[b:b + batch]
            enc = tok([text(q, sid) for q, sid in pb], return_tensors="pt", padding=True,
                      truncation=True, max_length=2048).to("cuda")
            with torch.no_grad():
                h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
                lg = model.lm_head(h).float()[:, [no, yes]]
            p = torch.softmax(lg, -1)[:, 1].cpu().numpy()
            for (q, sid), v in zip(pb, p):
                f.write(json.dumps({"qid": q, "sid": sid, "score": float(v)}) + "\n")
            f.flush()
            if (b // batch) % 100 == 0:
                print(f"{b + len(pb)}/{len(pairs)}", flush=True)
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Reranker-4B")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--first", default="base", choices=KINDS)
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    if a.score:
        score_pairs(a.model, a.batch, a.k, a.first)
        return

    tag = a.model.split("/")[-1] + ("" if (a.first, a.k) == ("base", K) else f"_{a.first}{a.k}")
    rerank_audiollm.K = a.k  # fuse() reorders inside the top-k
    from first_stage_recall import get_first_stage
    # fuse() expects ranking scores; use the log-odds of P(yes) so z-scoring is not squashed
    llm = {}
    for o in map(json.loads, open(cache_path(a.model))):
        p = min(max(o["score"], 1e-6), 1 - 1e-6)
        llm[(o["qid"], o["sid"])] = float(np.log(p / (1 - p)))
    qids, sids, s = get_first_stage(a.first)
    qrels = E.load_qrels()
    tr = [i for i, q in enumerate(qids) if q in qrels]
    te = [i for i, q in enumerate(qids) if q.startswith("test_")]
    trq = [qids[i] for i in tr]

    grid = np.round(np.linspace(0, 1, 21), 2)
    per = {lam: E.evaluate(fuse(trq, sids, s[tr], llm, lam), qrels)[1] for lam in grid}
    print("  ".join(f"{lam:.1f}:{np.mean(list(per[lam].values())):.4f}" for lam in grid[::2]))
    fold = np.random.default_rng(0).permutation(len(trq)) % 5
    oof, chosen = {}, []
    for k in range(5):
        lam = max(grid, key=lambda l: np.mean([per[l][q] for q, f in zip(trq, fold) if f != k]))
        chosen.append(float(lam))
        oof.update({q: per[lam][q] for q, f in zip(trq, fold) if f == k})
    best = float(max(grid, key=lambda l: np.mean(list(per[l].values()))))
    print(f"first stage: {np.mean(list(per[0.0].values())):.4f}   reranker alone: {np.mean(list(per[1.0].values())):.4f}")
    print(f"fused, OOF nDCG@10: {np.mean(list(oof.values())):.4f}  (lam per fold {chosen}; on all train {best})")
    missing = sum(any((qids[i], sids[j]) not in llm for j in np.argsort(-s[i])[:a.k]) for i in tr + te)
    print(f"queries with unscored candidates (kept in first-stage order): {missing}")

    for split, idx in [("train", tr), ("test", te)]:
        E.write_run(fuse([qids[i] for i in idx], sids, s[idx], llm, best), ROOT / "runs" / f"rerank_{tag}_{split}.csv")
    print(f"wrote runs/rerank_{tag}_{{train,test}}.csv")


if __name__ == "__main__":
    main()
