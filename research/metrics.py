"""Labels, metrics and paired statistics shared by all experiments.

Audio: nDCG@10 with graded gains 2/1/0, unjudged clips gain 0, IDCG from the judged clips
       (identical to task1/src/evaluate.py, i.e. the Kaggle metric).
Video: MRR@10 with one correct video per query (the Kaggle metric).
Top-10 overlap: |top10(variant) ∩ top10(reference)| / 10.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

IRIE = Path(__file__).resolve().parent.parent


def load_labels(task):
    if task == "audio":
        q = defaultdict(dict)
        for r in csv.DictReader(open(IRIE / "task1" / "irie2026-rwsbench" / "train" / "qrels.csv")):
            q[r["query_id"]][r["sound_id"]] = int(r["relevance"])
        return dict(q)
    out = {}
    for split in ["train", "dev"]:
        for o in map(json.loads, open(IRIE / "task2" / "data" / "queries" / f"{split}.jsonl")):
            out[o["query_id"]] = o["answer"]
    return out


def ndcg10(ranking, judged):
    seen, dcg = set(), 0.0
    for i, s in enumerate(ranking[:10]):
        if s in seen:
            continue
        seen.add(s)
        dcg += judged.get(s, 0) / math.log2(i + 2)
    ideal = sorted(judged.values(), reverse=True)[:10]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr10(ranking, answer):
    r = ranking[:10]
    return 1.0 / (r.index(answer) + 1) if answer in r else 0.0


def metric(task, ranking, label):
    return ndcg10(ranking, label) if task == "audio" else mrr10(ranking, label)


METRIC_NAME = {"audio": "nDCG@10", "video": "MRR@10"}


def overlap10(a, b):
    return len(set(a[:10]) & set(b[:10])) / 10


def paired_bootstrap(diff, n=10000, seed=0):
    """Mean of per-query differences and its percentile 95% CI over resampled queries."""
    d = np.asarray(diff, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mean_ci(x, n=10000, seed=0):
    return paired_bootstrap(x, n, seed)
