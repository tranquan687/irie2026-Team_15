"""Compare two cleaning prompts on the audio task (run evaluate_cleaning.py for both first).

Reports, for each version: nDCG@10 and its change from the original, length, the novel-content-word
rate, the share over 40 words, and the share of inputs over MS-CLAP's 74 usable GPT-2 tokens once
50/100/200% noise is added (assuming the noise has the same token rate). Also the paired change
v2 - v1 with a 95% bootstrap CI, and the queries that changed most.

    python research/compare_clean_versions.py --a v1 --b v2
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import metrics as M
from evaluate_cleaning import content_words

R = Path(__file__).resolve().parent / "results"


def load(v):
    sfx = "" if v == "v1" else f"_{v}"
    return {r["query_id"]: r for r in csv.DictReader(open(R / f"cleaning_audio{sfx}_per_query.csv"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="v1")
    ap.add_argument("--b", default="v2")
    a = ap.parse_args()
    gpt2 = AutoTokenizer.from_pretrained("gpt2")
    A, B = load(a.a), load(a.b)
    qids = sorted(A)
    out = {}
    for v, D in [(a.a, A), (a.b, B)]:
        o = np.array([float(D[q]["nDCG@10_original"]) for q in qids])
        c = np.array([float(D[q]["nDCG@10_clean"]) for q in qids])
        words = np.array([len(D[q]["clean"].split()) for q in qids])
        toks = np.array([len(gpt2.encode(D[q]["clean"])) for q in qids])
        nov = []
        for q in qids:
            co, cc = set(content_words(D[q]["original"])), content_words(D[q]["clean"])
            nov.append(np.mean([w not in co for w in cc]) if cc else 0.0)
        m, lo, hi = M.paired_bootstrap(c - o)
        out[v] = {"ndcg_clean": float(c.mean()), "ndcg_original": float(o.mean()), "delta_vs_original": [m, lo, hi],
                  "words_mean": float(words.mean()), "words_median": float(np.median(words)),
                  "over_40_words": float(np.mean(words > 40)), "tokens_mean": float(toks.mean()),
                  "novel_rate_mean": float(np.mean(nov)), "queries_novel_over_30pct": float(np.mean(np.array(nov) > 0.3)),
                  **{f"over_74_tokens_at_{int(k * 100)}pct_noise": float(np.mean(toks * (1 + k) > 74)) for k in (0.5, 1, 2)}}
        out[v]["_per_query"] = c
    d = out[a.b].pop("_per_query") - out[a.a].pop("_per_query")
    m, lo, hi = M.paired_bootstrap(d)
    out[f"{a.b}_minus_{a.a}"] = {"delta": m, "ci95": [lo, hi], "wins": int((d > 1e-9).sum()),
                                 "ties": int((np.abs(d) <= 1e-9).sum()), "losses": int((d < -1e-9).sum())}
    print(json.dumps(out, indent=1))
    json.dump(out, open(R / f"compare_audio_{a.a}_{a.b}.json", "w"), indent=1)

    order = np.argsort(d)
    for name, idx in [("largest losses", order[:5]), ("largest gains", order[::-1][:5])]:
        print(f"\n== {name} ({a.b} vs {a.a})")
        for i in idx:
            q = qids[i]
            print(f"{q} {d[i]:+.3f}\n  {a.a}: {A[q]['clean']}\n  {a.b}: {B[q]['clean']}")


if __name__ == "__main__":
    main()
