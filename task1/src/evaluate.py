"""nDCG@10 exactly as the competition defines it.

- graded relevance 2/1/0; unjudged pairs count as 0
- a repeated sound_id counts only once (later copies score 0)
- IDCG@10 is computed from the judged clips of the query
- a query with no ranking scores 0

Usage:
    python src/evaluate.py runs/baseline_train.csv            # vs train/qrels.csv
    python src/evaluate.py RUN.csv --qrels path/to/qrels.csv
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "irie2026-rwsbench"


def load_qrels(path=DATA / "train" / "qrels.csv"):
    qrels = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            qrels[r["query_id"]][r["sound_id"]] = int(r["relevance"])
    return dict(qrels)


def load_run(path):
    """Submission-format CSV -> {query_id: [sound_id, ...]}"""
    run = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            run[r["query_id"]] = r["sound_ids"].split()
    return run


def ndcg_at_10(ranking, judged):
    seen, dcg = set(), 0.0
    for i, sid in enumerate(ranking[:10]):
        if sid in seen:
            continue
        seen.add(sid)
        dcg += judged.get(sid, 0) / math.log2(i + 2)
    ideal = sorted(judged.values(), reverse=True)[:10]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(run, qrels, query_ids=None):
    """Mean nDCG@10 over query_ids (default: every query in qrels)."""
    qids = list(query_ids) if query_ids is not None else list(qrels)
    per_query = {q: ndcg_at_10(run.get(q, []), qrels[q]) for q in qids}
    return sum(per_query.values()) / len(per_query), per_query


def write_run(run, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "sound_ids"])
        for q, ids in run.items():
            w.writerow([q, " ".join(ids[:10])])


def _self_test():
    judged = {"a": 2, "b": 1, "c": 0}
    assert abs(ndcg_at_10(["a", "b"], judged) - 1.0) < 1e-12
    assert ndcg_at_10(["c", "x"], judged) == 0.0
    # duplicate counts once: ["a","a"] == ["a", <irrelevant>]
    assert ndcg_at_10(["a", "a"], judged) == ndcg_at_10(["a", "zz"], judged)
    # swapped order is worse than ideal
    assert ndcg_at_10(["b", "a"], judged) < 1.0
    # missing query scores 0
    assert evaluate({}, {"q": judged})[0] == 0.0


if __name__ == "__main__":
    _self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--qrels", default=str(DATA / "train" / "qrels.csv"))
    a = ap.parse_args()
    qrels = load_qrels(a.qrels)
    run = load_run(a.run)
    score, _ = evaluate(run, qrels)
    covered = sum(q in run for q in qrels)
    print(f"nDCG@10 = {score:.4f}  ({covered}/{len(qrels)} queries in run)")
