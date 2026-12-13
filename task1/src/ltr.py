"""Learning to rank (LightGBM LambdaMART) over the first stage's top-K candidates.

Candidates: top-K of the first stage (--first base: equal-weight 7-source ensemble;
--first prfgraph: + audio PRF and kNN smoothing, see src/first_stage_recall.py).
Features per (query, clip):
    every representation of every cached score source (z-scored over the corpus per query),
    the first-stage score and rank, the audio PRF score and audio-neighbour mean score,
    the text reranker's log-odds (if cached; missing pairs are NaN),
    log clip duration, and clip priors from the TRAINING queries only
    (how often the clip was judged / judged relevant) -- recomputed inside each CV fold.
Labels: qrels relevance 2/1/0, unjudged = 0 (as the metric counts it).

Reports out-of-fold nDCG@10 (5-fold by query) for a few fixed parameter sets next to
the first stage, then trains on all train queries and writes runs/ltr_{train,test}.csv
with the parameter set chosen by OOF score (train run = OOF predictions).

    python src/ltr.py
    python src/ltr.py --first prfgraph --k 50 --tag _prfgraph50
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

import evaluate as E
import rerank_audiollm
from first_stage_recall import KINDS, PRFGRAPH, clip_embeddings, get_first_stage, knn_matrix, prf, z as zscore

K = rerank_audiollm.K

ROOT = Path(__file__).resolve().parent.parent
RW = "Qwen3-8B"
PARAMS = {
    "small": dict(num_leaves=7, learning_rate=0.03, n_estimators=300, min_child_samples=40,
                  colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=5.0),
    "medium": dict(num_leaves=15, learning_rate=0.03, n_estimators=400, min_child_samples=30,
                   colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=5.0),
    "tiny": dict(num_leaves=4, learning_rate=0.05, n_estimators=200, min_child_samples=60,
                 colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=10.0),
}


def build(qids, sids, s, cand):
    """Static features: [Q, K, F] array and names (priors are added per fold)."""
    feats, names = [], []
    rows = np.arange(len(qids))[:, None]
    for f in sorted((ROOT / "cache").glob(f"*/scores_{RW}.npz")):
        z = np.load(f)
        assert list(z["qids"]) == qids
        for k in z.files:
            if k in ("qids", "sound_ids"):
                continue
            feats.append(z[k][rows, cand])
            names.append(f"{f.parent.name}:{k}")
    feats.append(s[rows, cand]); names.append("first_stage")
    base = rerank_audiollm.first_stage()[2]
    embs = clip_embeddings(sids)
    zb = zscore(base)
    feats.append(prf(base, embs, PRFGRAPH["m"])[rows, cand]); names.append("prf")
    feats.append((zb @ knn_matrix(embs, PRFGRAPH["k"]).T)[rows, cand]); names.append("audio_neighbours")
    feats.append(np.broadcast_to(np.arange(K, dtype=np.float32), cand.shape)); names.append("first_rank")
    for path in sorted((ROOT / "cache").glob("rerank_*.jsonl")):
        d = {}
        for o in map(json.loads, open(path)):
            p = o["score"]
            if "Reranker" in path.name:  # probability -> log-odds
                p = float(np.log(min(max(p, 1e-6), 1 - 1e-6) / (1 - min(max(p, 1e-6), 1 - 1e-6))))
            d[(o["qid"], o["sid"])] = p
        M = np.array([[d.get((q, sids[j]), np.nan) for j in cand[i]] for i, q in enumerate(qids)], np.float32)
        if np.isnan(M).mean() > 0.5:  # mostly unscored (e.g. the stopped audio-LLM run): skip
            print(f"skip {path.name}: {np.isnan(M).mean():.0%} missing")
            continue
        feats.append(M); names.append(path.stem)
    dur = {r["sound_id"]: float(r["duration_s"]) for r in csv.DictReader(open(E.DATA / "corpus.csv"))}
    feats.append(np.log1p(np.array([[dur[sids[j]] for j in row] for row in cand], np.float32))); names.append("log_duration")
    return np.stack(feats, -1).astype(np.float32), names


def priors(qrels, train_q, sids, cand, row_qids):
    """How often each candidate clip was judged / judged relevant in train_q.

    Leave-one-query-out: for a row whose query is itself in train_q, that query's own
    judgements are removed, otherwise the prior leaks the row's label into training.
    """
    judged, rel = defaultdict(int), defaultdict(float)
    for q in train_q:
        for sid, r in qrels[q].items():
            judged[sid] += 1
            rel[sid] += r
    in_train = set(train_q)
    out = np.zeros(cand.shape + (2,), np.float32)
    for i, q in enumerate(row_qids):
        own = qrels.get(q, {}) if q in in_train else {}
        for c, j in enumerate(cand[i]):
            sid = sids[j]
            out[i, c, 0] = judged[sid] - (sid in own)
            out[i, c, 1] = rel[sid] - own.get(sid, 0)
    return out


def labels(qids, sids, cand, qrels):
    return np.array([[qrels.get(q, {}).get(sids[j], 0) for j in cand[i]] for i, q in enumerate(qids)], np.int32)


def fit(X, y, params, seed=0):
    m = lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=10, label_gain=[0, 1, 2],
                       random_state=seed, verbose=-1, **params)
    m.fit(X.reshape(-1, X.shape[-1]), y.reshape(-1), group=[X.shape[1]] * X.shape[0])
    return m


def to_run(qids, sids, cand, pred):
    return {q: [sids[j] for j in cand[i][np.argsort(-pred[i])][:10]] for i, q in enumerate(qids)}


def main():
    global K
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--priors", action="store_true", help="add clip popularity priors (leave-one-query-out)")
    ap.add_argument("--first", default="base", choices=KINDS)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--tag", default="", help="suffix for the run files")
    a = ap.parse_args()
    K = a.k

    qids, sids, s = get_first_stage(a.first)
    cand = np.argsort(-s, 1)[:, :K]
    X, names = build(qids, sids, s, cand)
    qrels = E.load_qrels()
    y = labels(qids, sids, cand, qrels)
    tr = np.array([i for i, q in enumerate(qids) if q in qrels])
    te = np.array([i for i, q in enumerate(qids) if q.startswith("test_")])
    trq = [qids[i] for i in tr]
    print(f"{len(names) + 2 * a.priors} features, {len(tr)} train queries x {K} candidates")

    first = E.evaluate(to_run(trq, sids, cand[tr], -np.arange(K)[None].repeat(len(tr), 0)), qrels)[0]
    print(f"first stage (top-{K} order): {first:.4f}")

    fold = np.random.default_rng(0).permutation(len(tr)) % a.folds
    oof_pred, results = {}, {}
    for name, params in PARAMS.items():
        pred = np.zeros((len(tr), K), np.float32)
        for k in range(a.folds):
            fit_i, val_i = np.where(fold != k)[0], np.where(fold == k)[0]
            Xf = X[tr]
            if a.priors:
                Xf = np.concatenate([Xf, priors(qrels, [trq[i] for i in fit_i], sids, cand[tr], trq)], -1)
            # average a few seeds: LambdaMART on ~220 queries is noisy
            pred[val_i] = np.mean([fit(Xf[fit_i], y[tr][fit_i], params, seed).predict(
                Xf[val_i].reshape(-1, Xf.shape[-1])).reshape(len(val_i), K) for seed in range(3)], 0)
        results[name] = E.evaluate(to_run(trq, sids, cand[tr], pred), qrels)
        oof_pred[name] = pred
        print(f"LambdaMART [{name:6s}] OOF nDCG@10: {results[name][0]:.4f}", flush=True)

    best = max(results, key=lambda n: results[n][0])
    d = np.array([results[best][1][q] for q in trq]) - np.array(
        [E.ndcg_at_10([sids[j] for j in cand[i][:10]], qrels[q]) for i, q in zip(tr, trq)])
    bs = np.sort([np.random.default_rng(b).choice(d, len(d)).mean() for b in range(5000)])
    print(f"\nbest: {best}; vs first stage: +{d.mean():.4f}  95% CI [{bs[125]:.4f}, {bs[4875]:.4f}]  "
          f"better {int((d > 1e-9).sum())} / worse {int((d < -1e-9).sum())}")

    Xall = np.concatenate([X, priors(qrels, trq, sids, cand, qids)], -1) if a.priors else X
    models = [fit(Xall[tr], y[tr], PARAMS[best], seed) for seed in range(3)]
    imp = np.mean([m.booster_.feature_importance("gain") for m in models], 0)
    fnames = names + (["prior_judged", "prior_rel"] if a.priors else [])
    print("top features (gain):", ", ".join(f"{fnames[i]}" for i in np.argsort(-imp)[:10]))
    pred_te = np.mean([m.predict(Xall[te].reshape(-1, Xall.shape[-1])).reshape(len(te), K) for m in models], 0)
    E.write_run(to_run(trq, sids, cand[tr], oof_pred[best]), ROOT / "runs" / f"ltr{a.tag}_train.csv")
    E.write_run(to_run([qids[i] for i in te], sids, cand[te], pred_te), ROOT / "runs" / f"ltr{a.tag}_test.csv")
    print(f"wrote runs/ltr{a.tag}_{{train,test}}.csv  (train run = out-of-fold predictions)")


if __name__ == "__main__":
    main()
