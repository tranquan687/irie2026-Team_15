"""Improve the first stage's recall with the corpus' own audio structure.

Start: the equal-weight 7-source ensemble (src/rerank_audiollm.first_stage), score s.
Clip embeddings: per CLAP model, mean of the clip's window embeddings (L2-normalised).

Methods (each tuned by nested 5-fold CV on nDCG@10; recall@K reported in-sample for the
chosen config and OOF nDCG@10 for honesty):
    rrf    reciprocal-rank fusion of the 7 sources' fused scores instead of the z-mean
    prf    Rocchio in audio space: centroid of the top-m clips' embeddings, scored against
           every clip (cosine, averaged over CLAP models, z-scored); s' = s + beta * prf
    graph  kNN smoothing: s'_i = s_i + alpha * mean of s over the clip's k nearest
           audio neighbours (cosine averaged over CLAP models)
    prf+graph  both

    python src/first_stage_recall.py [--rewrites Qwen3-8B Qwen3-8B-sample3]
"""
import argparse
import itertools
from pathlib import Path

import numpy as np

import evaluate as E
from rerank_audiollm import SOURCES, W_RAW

ROOT = Path(__file__).resolve().parent.parent
CLAPS = ["msclap2023", "larger_clap_general", "clap-htsat-unfused", "clap-htsat-fused",
         "larger_clap_music_and_speech"]


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def source_scores(rws):
    """[n_sources, Q, N] fused per-source scores; combo averaged over the rewrite sets."""
    out = []
    for t in SOURCES:
        zs = [np.load(ROOT / "cache" / t / f"scores_{rw}.npz") for rw in rws]
        out.append(W_RAW * zs[0]["raw"] + (1 - W_RAW) * np.mean([zz["combo"] for zz in zs], 0))
    z0 = np.load(ROOT / "cache" / SOURCES[0] / f"scores_{rws[0]}.npz")
    return np.stack(out), list(z0["qids"]), list(z0["sound_ids"])


def clip_embeddings(sids):
    embs = []
    for t in CLAPS:
        d = np.load(ROOT / "cache" / t / "audio_windows.npz")
        assert list(d["sound_ids"]) == sids, t
        e = np.zeros((len(sids), d["emb"].shape[1]), np.float32)
        np.add.at(e, d["clip_idx"], d["emb"].astype(np.float32))
        embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return embs


def rrf(S, k=60):
    ranks = np.argsort(np.argsort(-S, 2), 2)
    return (1.0 / (k + ranks)).sum(0)


def prf(s, embs, m):
    top = np.argsort(-s, 1)[:, :m]
    out = 0
    for e in embs:
        c = e[top].mean(1)
        out = out + z(c @ e.T)
    return z(out / len(embs))


def knn_matrix(embs, k):
    sim = np.mean([e @ e.T for e in embs], 0)
    np.fill_diagonal(sim, -np.inf)
    nb = np.argpartition(-sim, k, 1)[:, :k]
    A = np.zeros_like(sim)
    np.put_along_axis(A, nb, 1.0 / k, 1)
    return A


def ranking(s, sids, qids, k=10):
    top = np.argsort(-s, 1)[:, :k]
    return {q: [sids[j] for j in top[i]] for i, q in enumerate(qids)}


def recall_at(s, sids, qids, qrels, ks=(10, 30, 50, 100)):
    order = np.argsort(-s, 1)
    out = {}
    for K in ks:
        r = []
        for i, q in enumerate(qids):
            rel = {d for d, v in qrels[q].items() if v > 0}
            if rel:
                r.append(len(rel & {sids[j] for j in order[i, :K]}) / len(rel))
        out[K] = np.mean(r)
    return out


def nested_cv(per_cfg, qids, folds=5, seed=0):
    fold = np.random.default_rng(seed).permutation(len(qids)) % folds
    oof, chosen = {}, []
    for k in range(folds):
        tr = [q for q, f in zip(qids, fold) if f != k]
        best = max(per_cfg, key=lambda c: np.mean([per_cfg[c][q] for q in tr]))
        chosen.append(best)
        oof.update({q: per_cfg[best][q] for q, f in zip(qids, fold) if f == k})
    full = max(per_cfg, key=lambda c: np.mean(list(per_cfg[c].values())))
    return np.mean(list(oof.values())), full, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrites", nargs="*", default=["Qwen3-8B"])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--write", action="store_true", help="write runs/first_stage_<method>_{train,test}.csv")
    a = ap.parse_args()

    S, allq, sids = source_scores(a.rewrites)
    qrels = {q: v for q, v in E.load_qrels().items() if q not in set(a.exclude)}
    tr = [i for i, q in enumerate(allq) if q in qrels]
    qids = [allq[i] for i in tr]
    base_all = S.mean(0)
    embs = clip_embeddings(sids)

    def per_query(s_tr):
        return E.evaluate(ranking(s_tr, sids, qids), qrels)[1]

    def report(name, s_all, oof=None, cfg=None):
        s_tr = s_all[tr]
        nd = np.mean(list(per_query(s_tr).values()))
        rc = recall_at(s_tr, sids, qids, qrels)
        extra = f"  OOF {oof:.4f}" if oof is not None else ""
        print(f"{name:12s} nDCG@10 {nd:.4f}{extra}  recall@10/30/50/100 "
              + " ".join(f"{rc[k]:.3f}" for k in rc) + (f"  cfg={cfg}" if cfg else ""), flush=True)

    report("baseline", base_all)
    base_per = per_query(base_all[tr])

    results = {}
    # RRF
    per = {k: per_query(rrf(S[:, tr], k)) for k in (10, 30, 60, 100)}
    oof, best, _ = nested_cv(per, qids)
    results["rrf"] = (rrf(S, best), oof, best)

    # PRF
    prf_cache = {m: prf(base_all, embs, m) for m in (3, 5, 10, 20)}
    betas = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
    per = {(m, b): per_query(base_all[tr] + b * prf_cache[m][tr]) for m in prf_cache for b in betas}
    oof, (m, b), _ = nested_cv(per, qids)
    results["prf"] = (base_all + b * prf_cache[m], oof, (m, b))

    # graph smoothing
    A = {k: knn_matrix(embs, k) for k in (3, 5, 10, 20)}
    zb = z(base_all)
    alphas = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
    per = {(k, al): per_query(zb[tr] + al * (zb[tr] @ A[k].T)) for k in A for al in alphas}
    oof, (k, al), _ = nested_cv(per, qids)
    results["graph"] = (zb + al * (zb @ A[k].T), oof, (k, al))

    # both: graph on top of prf
    per = {}
    for m, b, kk, al in itertools.product((5, 10), (0.2, 0.3, 0.5), (5, 10), (0.2, 0.3, 0.5)):
        s1 = z(base_all[tr] + b * prf_cache[m][tr])
        per[(m, b, kk, al)] = per_query(s1 + al * (s1 @ A[kk].T))
    oof, (m, b, kk, al), _ = nested_cv(per, qids)
    s1 = z(base_all + b * prf_cache[m])
    results["prf+graph"] = (s1 + al * (s1 @ A[kk].T), oof, (m, b, kk, al))

    for name, (s_all, oof, cfg) in results.items():
        report(name, s_all, oof, cfg)
        d = np.array([per_query(s_all[tr])[q] - base_per[q] for q in qids])
        bs = np.sort([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(3000)])
        print(f"{'':12s} vs baseline (in-sample, chosen cfg): {d.mean():+.4f}  95% CI [{bs[75]:+.4f}, {bs[2925]:+.4f}]")
        if a.write:
            te = [i for i, q in enumerate(allq) if q.startswith("test_")]
            for split, idx in [("train", tr), ("test", te)]:
                E.write_run(ranking(s_all[idx], sids, [allq[i] for i in idx]),
                            ROOT / "runs" / f"first_stage_{name}_{split}.csv")


if __name__ == "__main__":
    main()


PRFGRAPH = dict(m=10, beta=0.3, k=10, alpha=0.2)  # chosen by the CV above (prf+graph)


# adapted CLAP sources (src/adapter.py, out-of-fold on train) and the raw/combo weight
# src/ensemble.py chose for "7 sources + these 5"
ADAPTED = {"adapt": 0.5, "adapt2": 0.3}
KINDS = ["base", "prfgraph", "adapt", "adapt_prfgraph", "adapt2"]


def get_first_stage(kind="base"):
    """(qids, sids, scores) of the first stage.

    base      the 7-source z-mean (src/rerank_audiollm.first_stage)
    adapt     + the 5 adapted CLAP sources (12 sources, w_raw 0.5 as chosen by src/ensemble.py)
    adapt2    same with the adapter trained on 4 rewrite views + 5 seeds (w_raw 0.3)
    *prfgraph + audio PRF and kNN smoothing (PRFGRAPH)
    """
    from rerank_audiollm import SOURCES, first_stage
    assert kind in KINDS, kind
    name = kind.split("_")[0]
    if name in ADAPTED:
        qids, sids, s = first_stage(sources=SOURCES + [f"{t}+{name}" for t in CLAPS], w_raw=ADAPTED[name])
    else:
        qids, sids, s = first_stage()
    if not kind.endswith("prfgraph"):
        return qids, sids, s
    p = PRFGRAPH
    embs = clip_embeddings(sids)
    s1 = z(s + p["beta"] * prf(s, embs, p["m"]))
    return qids, sids, s1 + p["alpha"] * (s1 @ knn_matrix(embs, p["k"]).T)
