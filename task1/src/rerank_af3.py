"""Rerank the first stage's top-K by letting Audio Flamingo 3 listen to each candidate.

For each (query, clip) pair AF3 hears up to 30 s of the clip (the whole clip if short, else
the segment around the CLAP window best matching the query, src/rerank_audiollm.best_segments)
and is asked whether it is the requested sound; score = logit(Yes) - logit(No) of the first
answer token. Scores cached in cache/rerank_af3.jsonl (resumable).
Fusion inside the top-K as in src/rerank_audiollm.fuse, lam picked by 5-fold CV (OOF reported).

    python src/rerank_af3.py --score [--limit 60]   # score pairs (optionally first N train queries)
    python src/rerank_af3.py                        # fuse + evaluate + write runs
"""
import argparse
import json
from pathlib import Path

import numpy as np

import evaluate as E
import rerank_audiollm as RA
from baseline_clap import load_queries
from cache_scores import load_rewrites
from first_stage_recall import get_first_stage, nested_cv

ROOT = Path(__file__).resolve().parent.parent
MODEL = "nvidia/audio-flamingo-3-hf"
CACHE = ROOT / "cache" / "rerank_af3.jsonl"
FIRST, K, SR, SEG = "adapt2", 30, 16000, 30.0


def prompt_text(q, rw):
    body = " ".join(q["query"].split())
    if len(body) > 600:
        body = body[:600] + " ..."
    caps = "; ".join(rw[q["query_id"]]["captions"][:3])
    return (f"Someone posted this request for a sound effect:\nTitle: {q['title'].strip()}\nRequest: {body}\n\n"
            f"In short, they want: {caps}\n\n"
            "Does this audio clip contain the requested sound, so it would satisfy the request? Answer Yes or No.")


def score_pairs(batch, limit):
    import librosa
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

    rw = load_rewrites()
    qs = {q["query_id"]: q for q in load_queries("train") + load_queries("test")}
    qids, sids, s = get_first_stage(FIRST)
    cand = np.argsort(-s, 1)[:, :K]
    rows = range(len(qids))
    if limit:
        rows = [i for i, q in enumerate(qids) if q.startswith("train_")][:limit]
    done = {(o["qid"], o["sid"]) for o in map(json.loads, open(CACHE))} if CACHE.exists() else set()
    pairs = [(qids[i], sids[j]) for i in rows for j in cand[i] if (qids[i], sids[j]) not in done]
    sel = sorted(set(rows))
    starts = RA.best_segments([qids[i] for i in sel], sids, cand[sel], rw)
    print(f"{len(done)} pairs done, {len(pairs)} to go", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    tok = proc.tokenizer
    yes = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")})
    no = sorted({tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")})

    class Pairs(Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, i):
            q, sid = pairs[i]
            y, _ = librosa.load(E.DATA / "audio" / f"{sid}.mp3", sr=SR, mono=True, offset=starts[(q, sid)], duration=SEG)
            if len(y) < SR // 2:
                y = np.pad(y, (0, SR // 2 - len(y)))
            return q, sid, y

    loader = DataLoader(Pairs(), batch_size=batch, num_workers=8, prefetch_factor=2, collate_fn=lambda b: list(zip(*b)))
    n = 0
    with open(CACHE, "a") as f:
        for qb, sb, audios in loader:
            convs = [[{"role": "user", "content": [{"type": "text", "text": prompt_text(qs[q], rw)},
                                                   {"type": "audio", "audio": y}]}] for q, y in zip(qb, audios)]
            # no padding=True here: it would reach the audio feature extractor (see src/caption_af3.py)
            enc = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True).to("cuda")
            enc["input_features"] = enc["input_features"].to(torch.bfloat16)
            with torch.no_grad():
                h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
                lg = model.lm_head(h).float()
            sc = (torch.logsumexp(lg[:, yes], 1) - torch.logsumexp(lg[:, no], 1)).cpu().numpy()
            for q, sid, v in zip(qb, sb, sc):
                f.write(json.dumps({"qid": q, "sid": sid, "score": float(v)}) + "\n")
            f.flush()
            n += len(qb)
            if n % (batch * 50) < batch or n == len(pairs):
                print(f"{n}/{len(pairs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N train queries (pilot)")
    a = ap.parse_args()
    if a.score:
        return score_pairs(a.batch, a.limit)

    llm = {(o["qid"], o["sid"]): o["score"] for o in map(json.loads, open(CACHE))}
    RA.K = K
    qids, sids, s = get_first_stage(FIRST)
    qrels = E.load_qrels()
    # evaluate on the train queries whose candidates are all scored (all of them after a full run)
    tr = [i for i, q in enumerate(qids) if q in qrels and all((q, sids[j]) in llm for j in np.argsort(-s[i])[:K])]
    trq = [qids[i] for i in tr]
    grid = np.round(np.linspace(0, 1, 21), 2)
    per = {l: E.evaluate(RA.fuse(trq, sids, s[tr], llm, l), qrels, trq)[1] for l in grid}
    print(f"{len(trq)} train queries fully scored")
    print("  ".join(f"{l:.1f}:{np.mean(list(per[l].values())):.4f}" for l in grid[::2]))
    oof, best, chosen = nested_cv(per, trq)
    print(f"first stage {np.mean(list(per[0.0].values())):.4f}  AF3 alone {np.mean(list(per[1.0].values())):.4f}  "
          f"fused OOF {oof:.4f}  (lam folds {chosen}; all {best})")
    d = np.array([per[best][q] - per[0.0][q] for q in trq])
    bs = np.sort([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(3000)])
    print(f"fused vs first stage (in-sample lam): {d.mean():+.4f}  95% CI [{bs[75]:+.4f}, {bs[2925]:+.4f}]")
    te = [i for i, q in enumerate(qids) if q.startswith("test_")]
    if all((qids[i], sids[j]) in llm for i in te for j in np.argsort(-s[i])[:K]):
        for split, idx in [("train", tr), ("test", te)]:
            E.write_run(RA.fuse([qids[i] for i in idx], sids, s[idx], llm, best), ROOT / "runs" / f"rerank_af3_{split}.csv")
        print("wrote runs/rerank_af3_{train,test}.csv")


if __name__ == "__main__":
    main()
