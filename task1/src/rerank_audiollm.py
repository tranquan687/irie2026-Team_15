"""Rerank the ensemble's top-K with an audio-language model (Qwen2-Audio-7B-Instruct).

1. First stage: equal-weight ensemble of the given score sources (raw/combo fused with w),
   as in src/ensemble.py; keep the top-K clips per query (train + test).
2. For each (query, clip) pair the model hears up to SEG seconds of the clip: the whole
   clip if short, else the segment around the CLAP window that best matches the query
   (larger_clap_general, rewritten query). It is asked whether the clip contains the
   requested sound; the score is logit("Yes") - logit("No") for the first answer token.
   Scores are cached in cache/rerank_<model>.jsonl (resumable).
3. Final score inside the top-K: (1 - lam) * z(first stage) + lam * z(LLM), with lam
   chosen by 5-fold CV on train (out-of-fold nDCG reported). Clips below K keep their order.

    python src/rerank_audiollm.py --score          # run the LLM on all pairs
    python src/rerank_audiollm.py                  # fuse + evaluate + write runs
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import evaluate as E
from baseline_clap import load_queries

ROOT = Path(__file__).resolve().parent.parent
DATA = E.DATA
SOURCES = ["msclap2023", "larger_clap_general", "clap-htsat-unfused", "clap-htsat-fused",
           "larger_clap_music_and_speech", "dense_Qwen3-Embedding-4B", "bm25"]
W_RAW, K, SEG, SR = 0.3, 30, 30.0, 16000
LLM = "Qwen/Qwen2-Audio-7B-Instruct"
CACHE = ROOT / "cache" / f"rerank_{LLM.split('/')[-1]}.jsonl"


def first_stage(rw="Qwen3-8B", sources=SOURCES, w_raw=W_RAW):
    S = [np.load(ROOT / "cache" / t / f"scores_{rw}.npz") for t in sources]
    qids, sids = list(S[0]["qids"]), list(S[0]["sound_ids"])
    raw = np.mean([s["raw"] for s in S], 0)
    combo = np.mean([s["combo"] for s in S], 0)
    return qids, sids, w_raw * raw + (1 - w_raw) * combo


def best_segments(qids, sids, cand, rw):
    """Start time (s) of the SEG-second segment to play for each candidate pair."""
    import torch
    from transformers import ClapModel, ClapProcessor

    from baseline_clap import embed_text

    dur = {r["sound_id"]: float(r["duration_s"]) for r in csv.DictReader(open(DATA / "corpus.csv"))}
    z = np.load(ROOT / "cache" / "larger_clap_general" / "audio_windows.npz")
    win, cidx = z["emb"].astype(np.float32), z["clip_idx"]
    first = np.searchsorted(cidx, np.arange(len(sids)))  # windows are stored clip by clip
    count = np.bincount(cidx, minlength=len(sids))
    m = ClapModel.from_pretrained("laion/larger_clap_general").cuda().eval()
    p = ClapProcessor.from_pretrained("laion/larger_clap_general")
    texts = [". ".join(rw[q]["captions"]) for q in qids]
    Q = embed_text(m, p, texts, "cuda")
    starts = {}
    for qi, q in enumerate(qids):
        for j in cand[qi]:
            sid, d = sids[j], dur[sids[j]]
            if d <= SEG:
                starts[(q, sid)] = 0.0
                continue
            n = count[j]
            # window start times, reproducing src/embed_audio_clap.py (10 s windows)
            all_starts = np.arange(0, max(d - 1, 0), 10.0)
            ws = all_starts if len(all_starts) <= n else all_starts[np.linspace(0, len(all_starts) - 1, n).round().astype(int)]
            k = int(np.argmax(win[first[j]:first[j] + n] @ Q[qi]))
            centre = ws[min(k, len(ws) - 1)] + 5.0
            starts[(q, sid)] = float(np.clip(centre - SEG / 2, 0, d - SEG))
    return starts


def prompt_text(q, rw):
    body = " ".join(q["query"].split())
    if len(body) > 600:
        body = body[:600] + " ..."
    caps = "; ".join(rw[q["query_id"]]["captions"][:3])
    return (f"Someone posted this request for a sound effect:\nTitle: {q['title'].strip()}\nRequest: {body}\n\n"
            f"In short, they want: {caps}\n\n"
            "Listen to the audio clip. Does it contain the requested sound, so it would satisfy this request? "
            "Answer with Yes or No.")


def score_pairs(batch=8):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    import librosa

    from cache_scores import load_rewrites

    rw = load_rewrites()
    qs = {q["query_id"]: q for q in load_queries("train") + load_queries("test")}
    qids, sids, s = first_stage()
    cand = np.argsort(-s, 1)[:, :K]
    done = set()
    if CACHE.exists():
        done = {(o["qid"], o["sid"]) for o in map(json.loads, open(CACHE))}
    starts = best_segments(qids, sids, cand, rw)
    pairs = [(q, sids[j]) for qi, q in enumerate(qids) for j in cand[qi] if (q, sids[j]) not in done]
    print(f"{len(done)} pairs done, {len(pairs)} to go", flush=True)

    proc = AutoProcessor.from_pretrained(LLM)
    proc.tokenizer.padding_side = "left"
    model = Qwen2AudioForConditionalGeneration.from_pretrained(LLM, dtype=torch.bfloat16, device_map="cuda").eval()
    yes = [proc.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes")]
    no = [proc.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("No", " No")]

    class Pairs(Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, i):
            q, sid = pairs[i]
            y, _ = librosa.load(DATA / "audio" / f"{sid}.mp3", sr=SR, mono=True,
                                offset=starts[(q, sid)], duration=SEG)
            if len(y) < SR // 2:
                y = np.pad(y, (0, SR // 2 - len(y)))
            conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"},
                                                 {"type": "text", "text": prompt_text(qs[q], rw)}]}]
            return q, sid, proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False), y

    loader = DataLoader(Pairs(), batch_size=batch, num_workers=8, prefetch_factor=2,
                        collate_fn=lambda b: list(zip(*b)))
    n = 0
    with open(CACHE, "a") as f:
        for qb, sb, texts, audios in loader:
            enc = proc(text=list(texts), audio=list(audios), sampling_rate=SR, return_tensors="pt", padding=True).to("cuda")
            enc["input_features"] = enc["input_features"].to(torch.bfloat16)
            with torch.no_grad():
                # lm_head on the last position only (left padding: it is the last token)
                h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
                logits = model.lm_head(h).float()
            sc = (torch.logsumexp(logits[:, yes], 1) - torch.logsumexp(logits[:, no], 1)).cpu().numpy()
            for q, sid, v in zip(qb, sb, sc):
                f.write(json.dumps({"qid": q, "sid": sid, "score": float(v)}) + "\n")
            f.flush()
            n += len(qb)
            if n % (batch * 100) == 0 or n == len(pairs):
                print(f"{n}/{len(pairs)}", flush=True)


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def fuse(qids, sids, s, llm, lam):
    run = {}
    for qi, q in enumerate(qids):
        top = np.argsort(-s[qi])[:K]
        l = np.array([llm.get((q, sids[j]), np.nan) for j in top])
        if np.isnan(l).any():  # pair not scored: keep the first-stage order
            run[q] = [sids[j] for j in top[:10]]
            continue
        f = (1 - lam) * z(s[qi, top]) + lam * z(l)
        run[q] = [sids[j] for j in top[np.argsort(-f)][:10]]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true", help="run the audio LLM on the candidate pairs")
    a = ap.parse_args()
    if a.score:
        score_pairs()
        return

    llm = {(o["qid"], o["sid"]): o["score"] for o in map(json.loads, open(CACHE))}
    qids, sids, s = first_stage()
    qrels = E.load_qrels()
    tr = [i for i, q in enumerate(qids) if q in qrels]
    te = [i for i, q in enumerate(qids) if q.startswith("test_")]
    trq = [qids[i] for i in tr]

    grid = np.round(np.linspace(0, 1, 21), 2)
    per = {lam: E.evaluate(fuse(trq, sids, s[tr], llm, lam), qrels)[1] for lam in grid}
    for lam in grid[::2]:
        print(f"lam={lam:.2f}  nDCG@10={np.mean(list(per[lam].values())):.4f}")
    fold = np.random.default_rng(0).permutation(len(trq)) % 5
    oof, chosen = {}, []
    for k in range(5):
        lam = max(grid, key=lambda l: np.mean([per[l][q] for q, f in zip(trq, fold) if f != k]))
        chosen.append(lam)
        oof.update({q: per[lam][q] for q, f in zip(trq, fold) if f == k})
    best = max(grid, key=lambda l: np.mean(list(per[l].values())))
    print(f"\nfirst stage only (lam=0): {np.mean(list(per[0.0].values())):.4f}")
    print(f"reranked, OOF nDCG@10: {np.mean(list(oof.values())):.4f}  (lam per fold {chosen}; on all train {best})")
    rel_top = np.mean([any(qrels[q].get(sids[j], 0) > 0 for j in np.argsort(-s[i])[:K]) for i, q in zip(tr, trq)])
    print(f"queries with a relevant clip in the top-{K} candidates: {rel_top:.1%}")

    for split, idx in [("train", tr), ("test", te)]:
        E.write_run(fuse([qids[i] for i in idx], sids, s[idx], llm, best), ROOT / "runs" / f"rerank_{split}.csv")
    print("wrote runs/rerank_{train,test}.csv")


if __name__ == "__main__":
    main()
