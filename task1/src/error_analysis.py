"""Error analysis of the first stage on the train queries (out-of-fold adapter scores).

    python src/error_analysis.py [--first adapt2] [--examples 12]

Prints
  1. the nDCG@10 distribution;
  2. failure type per query, from the rank of its best relevant clip in the full ranking
     (top-10 / 11-30 / 31-100 / >100), and where the top-10 slots go (relevant / judged
     not relevant / never judged);
  3. nDCG by query property (length, links, video/song references, music, speech ...);
  4. relevant clips by duration: their rank, and how often they reach the top 10;
  5. a few of the worst queries with the rewrite, what was retrieved and what was relevant.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import evaluate as E
from baseline_clap import load_queries
from cache_scores import load_rewrites
from first_stage_recall import KINDS, get_first_stage

ROOT = Path(__file__).resolve().parent.parent

PROPS = {
    "link / url": r"https?://|www\.|\.com\b|youtu",
    "refers to video/film/game/song": r"\b(video|movie|film|trailer|game|episode|scene|song|track|youtube|clip from|show)\b",
    "music request": r"\b(music|melody|song|loop|beat|tune|chord|piano|guitar|drum|instrument|ambient music|soundtrack)\b",
    "speech / voice": r"\b(voice|speech|speak|say|saying|talk|scream|shout|whisper|laugh|vocal|words)\b",
    "ambience / atmosphere": r"\b(ambien|atmospher|background|room tone|environment|crowd|city|forest|rain|wind)\b",
    "foley / short sfx": r"\b(click|hit|impact|whoosh|swoosh|footstep|door|knock|slam|crash|pop|beep|button)\b",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="adapt2", choices=KINDS)
    ap.add_argument("--examples", type=int, default=12)
    a = ap.parse_args()

    qids, sids, s = get_first_stage(a.first)
    qrels = E.load_qrels()
    queries = {q["query_id"]: q for q in load_queries("train")}
    rw = load_rewrites()
    dur = {r["sound_id"]: float(r["duration_s"]) for r in csv.DictReader(open(E.DATA / "corpus.csv"))}
    caps = defaultdict(list)
    for path in ["captions_audio-flamingo-3-hf.jsonl", "captions_Qwen2-Audio-7B-Instruct.jsonl"]:
        for o in map(json.loads, open(ROOT / "cache" / path)):
            if o["seg"] == 0:
                caps[o["sound_id"]].append(o["caption"])
    tr = [i for i, q in enumerate(qids) if q in qrels]
    order = {qids[i]: np.argsort(-s[i]) for i in tr}
    rank_of = {q: {sids[j]: r for r, j in enumerate(o)} for q, o in order.items()}
    nd = {q: E.ndcg_at_10([sids[j] for j in order[q][:10]], qrels[q]) for q in order}
    Q = list(order)
    v = np.array([nd[q] for q in Q])

    print(f"=== 1. nDCG@10 over {len(Q)} train queries: mean {v.mean():.4f}, median {np.median(v):.3f}")
    for lo, hi in [(0, 0), (1e-9, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]:
        n = ((v >= lo) & (v <= hi)).sum() if lo == hi else ((v >= lo) & (v < hi)).sum()
        print(f"   {'= 0' if lo == hi else f'[{lo:.1f}, {min(hi, 1):.1f})':12s} {n:4d} queries ({n / len(Q):.0%})")
    print(f"   mean nDCG lost to the queries scoring 0: {(v == 0).sum() / len(Q):.3f} of the possible 1.0")

    print("\n=== 2. Failure type (rank of the best-ranked relevant clip, full ranking)")
    best = {q: min(rank_of[q][d] for d, r in qrels[q].items() if r > 0) for q in Q}
    buckets = [("top-10", 0, 10), ("11-30", 10, 30), ("31-100", 30, 100), ("101-500", 100, 500), (">500", 500, 10 ** 9)]
    for name, lo, hi in buckets:
        qs = [q for q in Q if lo <= best[q] < hi]
        print(f"   first relevant at {name:8s}: {len(qs):4d} queries ({len(qs) / len(Q):.0%})  mean nDCG {np.mean([nd[q] for q in qs]) if qs else 0:.3f}")
    slots = defaultdict(int)
    for q in Q:
        for j in order[q][:10]:
            r = qrels[q].get(sids[j])
            slots["relevant (2)" if r == 2 else "partly (1)" if r == 1 else "judged 0" if r == 0 else "never judged"] += 1
    print("   top-10 slots: " + ", ".join(f"{k} {n / (10 * len(Q)):.0%}" for k, n in sorted(slots.items())))
    unj = [sum(sids[j] not in qrels[q] for j in order[q][:10]) for q in Q]
    print(f"   queries with >= 8 never-judged clips in their top 10: {sum(u >= 8 for u in unj)}")
    nrel = np.array([sum(r > 0 for r in qrels[q].values()) for q in Q])
    print(f"   relevant clips per query: median {np.median(nrel):.0f}; nDCG for 1 relevant {np.mean(v[nrel == 1]):.3f} "
          f"({(nrel == 1).sum()} q), 2-4 {np.mean(v[(nrel >= 2) & (nrel <= 4)]):.3f}, 5+ {np.mean(v[nrel >= 5]):.3f}")

    print("\n=== 3. nDCG by query property (regex on title + request)")
    text = {q: (queries[q]["title"] + " " + queries[q]["query"]).lower() for q in Q}
    print(f"   {'all':34s} n={len(Q):4d}  nDCG {v.mean():.3f}")
    for name, pat in PROPS.items():
        has = [q for q in Q if re.search(pat, text[q])]
        not_ = [q for q in Q if q not in set(has)]
        print(f"   {name:34s} n={len(has):4d}  nDCG {np.mean([nd[q] for q in has]):.3f}   (without: {np.mean([nd[q] for q in not_]):.3f})")
    L = np.array([len(queries[q]["query"].split()) for q in Q])
    for lo, hi in [(0, 30), (30, 80), (80, 200), (200, 10 ** 6)]:
        m = (L >= lo) & (L < hi)
        print(f"   request length {lo:3d}-{hi if hi < 10 ** 6 else '':4} words   n={m.sum():4d}  nDCG {v[m].mean():.3f}")

    print("\n=== 4. Relevant clips by duration")
    for lo, hi in [(0, 5), (5, 15), (15, 30), (30, 120), (120, 600), (600, 10 ** 6)]:
        rk = [rank_of[q][d] for q in Q for d, r in qrels[q].items() if r > 0 and lo <= dur[d] < hi]
        corpus_n = sum(lo <= x < hi for x in dur.values())
        if rk:
            rk = np.array(rk)
            print(f"   {lo:4d}-{hi if hi < 10 ** 6 else '':5}s  corpus {corpus_n:4d} clips  relevant pairs {len(rk):4d}  "
                  f"median rank {np.median(rk):5.0f}  in top-10 {np.mean(rk < 10):.0%}  in top-50 {np.mean(rk < 50):.0%}")

    print(f"\n=== 5. Worst queries (nDCG 0, sorted by how far the first relevant clip is)")
    worst = sorted([q for q in Q if nd[q] == 0], key=lambda q: -best[q])
    step = max(1, len(worst) // a.examples)
    for q in worst[::step][:a.examples]:
        qq = queries[q]
        print(f"\n--- {q}  first relevant at rank {best[q] + 1}  | {qq['title'].strip()}")
        print(f"   request: {' '.join(qq['query'].split())[:300]}")
        print(f"   rewrite: {'; '.join(rw[q]['captions'][:2])[:250]}")
        for j in order[q][:3]:
            d = sids[j]
            print(f"   got  {d} ({dur[d]:.0f}s, {qrels[q].get(d, '-')}) {caps[d][0][:150] if caps[d] else ''}")
        for d, r in sorted(qrels[q].items(), key=lambda x: -x[1])[:2]:
            if r > 0:
                print(f"   want {d} ({dur[d]:.0f}s, rel {r}, rank {rank_of[q][d] + 1}) {caps[d][0][:150] if caps[d] else ''}")


if __name__ == "__main__":
    main()
