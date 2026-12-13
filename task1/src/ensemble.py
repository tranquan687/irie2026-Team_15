"""Ensemble cached CLAP score matrices (see src/cache_scores.py).

For a set of models M:
    RAW   = mean over M of the model's "raw" scores
    COMBO = mean over M of the model's "combo" scores
    final = w * RAW + (1 - w) * COMBO, w chosen by 5-fold CV on train (OOF nDCG reported)
Prints each model alone, the full ensemble, and leave-one-model-out ablations, then
writes runs/ensemble_<n>models_{train,test}.csv for the full ensemble (or --models).

    python src/ensemble.py                       # every model with a scores file
    python src/ensemble.py --models larger_clap_general msclap2023
"""
import argparse
from pathlib import Path

import numpy as np

import evaluate as E
from baseline_clap import rank
from retrieve_rewrites import cv_fusion

ROOT = Path(__file__).resolve().parent.parent


def load(tag, rw):
    z = np.load(ROOT / "cache" / tag / f"scores_{rw}.npz")
    return {k: z[k] for k in z.files}


def evaluate_set(models, S, qrels, train_idx, qids, sids):
    raw = np.mean([S[m]["raw"][train_idx] for m in models], 0)
    combo = np.mean([S[m]["combo"][train_idx] for m in models], 0)
    r = E.evaluate(rank(raw, sids, qids), qrels)[0]
    c = E.evaluate(rank(combo, sids, qids), qrels)[0]
    oof, ws, w = cv_fusion(raw, combo, qids, sids, qrels)
    return r, c, oof, w


def weighted_search(tags, S, qrels, train_idx, qids, sids, levels=(0, 1, 2),
                    wgrid=np.linspace(0, 1, 11), folds=5, seed=0):
    """Per-model weights in `levels` (and the raw/combo w) chosen by 5-fold CV.

    Every config is scored once per query; each fold then picks the config that is best
    on the other folds, so the returned OOF score is not tuned on itself.
    Returns (oof, best config on all train, per-fold chosen configs).
    """
    import itertools

    raws = np.stack([S[m]["raw"][train_idx] for m in tags])
    combos = np.stack([S[m]["combo"][train_idx] for m in tags])
    per_cfg = {}
    for mw in itertools.product(levels, repeat=len(tags)):
        if sum(mw) == 0:
            continue
        g = np.array(mw, dtype=np.float32)[:, None, None] / sum(mw)
        raw, combo = (g * raws).sum(0), (g * combos).sum(0)
        for w in wgrid:
            per_cfg[(mw, round(float(w), 2))] = E.evaluate(rank(w * raw + (1 - w) * combo, sids, qids), qrels)[1]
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
    ap.add_argument("--rewrites", default="Qwen3-8B")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--weighted", action="store_true", help="also search per-model weights (nested CV)")
    ap.add_argument("--exclude", nargs="*", default=[], help="train query ids left out of the evaluation")
    a = ap.parse_args()

    tags = a.models or sorted(p.parent.name for p in (ROOT / "cache").glob(f"*/scores_{a.rewrites}.npz"))
    S = {t: load(t, a.rewrites) for t in tags}
    allq = list(S[tags[0]]["qids"])
    sids = list(S[tags[0]]["sound_ids"])
    for t in tags:
        assert list(S[t]["qids"]) == allq and list(S[t]["sound_ids"]) == sids, t

    qrels = {q: v for q, v in E.load_qrels().items() if q not in set(a.exclude)}
    if a.exclude:
        print(f"evaluating on {len(qrels)} train queries ({len(a.exclude)} excluded)")
    train_idx = [i for i, q in enumerate(allq) if q in qrels]
    test_idx = [i for i, q in enumerate(allq) if q.startswith("test_")]
    qids = [allq[i] for i in train_idx]

    print(f"{'models':45s}  raw    combo  | fused OOF (w)")
    def show(name, models):
        r, c, oof, w = evaluate_set(models, S, qrels, train_idx, qids, sids)
        print(f"{name:45s}  {r:.4f} {c:.4f} | {oof:.4f} ({w:.1f})", flush=True)
        return oof, w

    for t in tags:
        show(t, [t])
    full_oof, full_w = show(f"ENSEMBLE of {len(tags)}", tags)
    if len(tags) > 2:
        for t in tags:
            show(f"  without {t}", [m for m in tags if m != t])

    mw, name = [1] * len(tags), f"ensemble_{len(tags)}models" + ("" if a.rewrites == "Qwen3-8B" else f"_{a.rewrites}")
    if a.weighted:
        oof, (mw_full, w_full), chosen = weighted_search(tags, S, qrels, train_idx, qids, sids)
        print(f"\nWEIGHTED (per-model weights in 0/1/2, nested 5-fold CV): OOF {oof:.4f}")
        for c in chosen:
            print(f"  fold pick: {dict(zip(tags, c[0]))}  w={c[1]}")
        print(f"  on all train: {dict(zip(tags, mw_full))}  w={w_full}")
        if oof > full_oof:
            mw, full_w, name = list(mw_full), w_full, name + "_weighted"
        else:
            print("  weighted is not better out-of-fold: keeping equal weights")

    g = np.array(mw, dtype=np.float32)[:, None, None] / sum(mw)
    for split, idx in [("train", train_idx), ("test", test_idx)]:
        raw = (g * np.stack([S[m]["raw"][idx] for m in tags])).sum(0)
        combo = (g * np.stack([S[m]["combo"][idx] for m in tags])).sum(0)
        run = rank(full_w * raw + (1 - full_w) * combo, sids, [allq[i] for i in idx])
        E.write_run(run, ROOT / "runs" / f"{name}_{split}.csv")
    print(f"wrote runs/{name}_{{train,test}}.csv  (weights: {dict(zip(tags, mw))}; w={full_w:.1f})")


if __name__ == "__main__":
    main()
