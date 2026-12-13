"""Supervised query-side adapter on a frozen CLAP model, trained on the train qrels.

The frozen audio side stays as cached (window embeddings, max+mean pooled per clip, as in
src/baseline_clap.clip_scores). The query embedding q (one of raw / joined / tags /
cap_embmean, see cache_scores.save_qemb) is mapped to
    q' = normalise(q + q W)            W: [D, D], initialised to 0 (= the zero-shot model)
and trained with a listwise loss: softmax over all clips (temperature tau, learned)
against the target distribution proportional to the graded relevance (2/1).
The four representations share W (4 training examples per query). L2 penalty on W.

Out-of-fold: train queries get scores from an adapter trained on the other 4 folds
(5-fold by query); test queries from an adapter trained on all train queries.
Output in the score-file format of src/cache_scores.py, as a new source
    cache/<tag>+adapt/scores_<rw>.npz   (raw, joined, tags, cap_embmean, combo)
so src/ensemble.py and the first stage can use it like any other source.

    python src/adapter.py --model larger_clap_general [--steps 200 --l2 1e-2]
    python src/adapter.py --all            # every CLAP model with cached query embeddings
    python src/adapter.py --all --views Qwen3-8B-sample3 Qwen3-8B-fewshot Qwen3-8B-think \
        --infer mean --seeds 5 --name adapt2   # rewrite views as augmentation + bagging
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import evaluate as E

ROOT = Path(__file__).resolve().parent.parent
REPS = ["raw", "joined", "tags", "cap_embmean"]
CLAPS = ["msclap2023", "larger_clap_general", "clap-htsat-unfused", "clap-htsat-fused",
         "larger_clap_music_and_speech"]


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


class Scorer:
    """Pooled clip scores on the GPU, differentiable in the query embeddings."""

    def __init__(self, tag, dev):
        d = ROOT / "cache" / tag
        # CLAP: audio windows; a text source (src/dense_qemb.py): caption segments
        z = np.load(d / "audio_windows.npz" if (d / "audio_windows.npz").exists() else d / "doc_segments.npz")
        self.win = torch.tensor(z["emb"].astype(np.float32), device=dev)
        self.cidx = torch.tensor(z["clip_idx"].astype(np.int64), device=dev)
        self.n = len(z["sound_ids"])
        self.sids = list(z["sound_ids"])
        self.count = torch.bincount(self.cidx, minlength=self.n).float()

    def __call__(self, q):  # [B, D] -> [B, n]
        s = q @ self.win.T
        idx = self.cidx[None].expand_as(s)
        mx = torch.full((len(q), self.n), -1e4, device=q.device).scatter_reduce(1, idx, s, "amax", include_self=False)
        mean = torch.zeros((len(q), self.n), device=q.device).index_add(1, self.cidx, s) / self.count
        return 0.5 * (mx + mean)


def adapt(W, q):
    return torch.nn.functional.normalize(q + q @ W, dim=-1)


def train(scorer, Q, Y, steps, l2, lr, batch=64, seed=0, J=None, hn=0.0):
    """Q: [R, n_q, D] query embeddings per representation; Y: [n_q, n_clips] relevance.
    J: [n_q, n_clips] judged mask; with hn > 0 a second listwise loss over the judged clips
    only (relevant vs heard-and-rejected) is added with weight hn (hard negatives)."""
    torch.manual_seed(seed)
    dev = Q.device
    D = Q.shape[-1]
    W = torch.zeros(D, D, device=dev, requires_grad=True)
    log_tau = torch.tensor(np.log(20.0), device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, log_tau], lr=lr)
    target = Y / Y.sum(1, keepdim=True)
    X = Q.reshape(-1, D)
    T = target.repeat(Q.shape[0], 1)
    Jr = J.repeat(Q.shape[0], 1) if hn > 0 else None
    for step in range(steps):
        b = torch.randint(0, len(X), (batch,), device=dev)
        logits = log_tau.exp() * scorer(adapt(W, X[b]))
        loss = -(T[b] * torch.log_softmax(logits, 1)).sum(1).mean() + l2 * (W ** 2).sum()
        if hn > 0:
            jl = logits.masked_fill(Jr[b] == 0, -1e4)
            loss = loss + hn * -(T[b] * torch.log_softmax(jl, 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach()


def scores(scorer, W, views):
    """Mean over query views (rewrite sets) of each representation's pooled scores."""
    with torch.no_grad():
        return {r: np.mean([scorer(adapt(W, v[r])).cpu().numpy() for v in views], 0) for r in REPS}


def run_model(tag, rw, steps, l2, lr, views=(), infer="base", seeds=1, name="adapt", hn=0.0, folds=5, dev="cuda"):
    """views: extra rewrite sets whose caption/tag embeddings are added as training examples
    (and, with infer='mean', averaged at inference). seeds: adapters averaged (bagging)."""
    scorer = Scorer(tag, dev)
    rws = [rw] + [v for v in views if v != rw]
    Z = [np.load(ROOT / "cache" / tag / f"qemb_{v}.npz") for v in rws]
    qids = list(Z[0]["qids"])
    assert all(list(z["qids"]) == qids for z in Z)
    qe = [{r: torch.tensor(z[r], device=dev) for r in REPS} for z in Z]
    qrels = E.load_qrels()
    sid_ix = {d: j for j, d in enumerate(scorer.sids)}
    tr = [i for i, q in enumerate(qids) if q in qrels and any(v > 0 for v in qrels[q].values())]
    Y = torch.zeros(len(qids), scorer.n, device=dev)
    J = torch.zeros(len(qids), scorer.n, device=dev)
    for i in tr:
        for d, v in qrels[qids[i]].items():
            Y[i, sid_ix[d]] = float(v)
            J[i, sid_ix[d]] = 1.0

    out = {r: np.zeros((len(qids), scorer.n), np.float32) for r in REPS}
    # training examples: raw once (it is the same text in every view), the rewritten reps per view
    train_reps = [(0, "raw")] + [(k, r) for k in range(len(qe)) for r in REPS if r != "raw"]
    infer_views = qe if infer == "mean" else qe[:1]

    def fit_score(fit_idx, score_idx):
        it = torch.tensor(fit_idx, device=dev)
        Q = torch.stack([qe[k][r][it] for k, r in train_reps])
        st = torch.tensor(score_idx, device=dev)
        res = [scores(scorer, train(scorer, Q, Y[it], steps, l2, lr, seed=s, J=J[it], hn=hn),
                      [{r: v[r][st] for r in REPS} for v in infer_views]) for s in range(seeds)]
        return {r: np.mean([x[r] for x in res], 0) for r in REPS}

    fold = np.random.default_rng(0).permutation(len(tr)) % folds
    train_rows = [i for i, q in enumerate(qids) if q in qrels]
    for k in range(folds):
        held = [tr[j] for j in range(len(tr)) if fold[j] == k]
        sc = fit_score([tr[j] for j in range(len(tr)) if fold[j] != k], held)
        for r in REPS:
            out[r][held] = sc[r]
    # test queries (and train queries without a relevant clip): the all-train adapter
    rest = [i for i in range(len(qids)) if i not in set(tr)]
    sc = fit_score(tr, rest)
    for r in REPS:
        out[r][rest] = sc[r]

    S = {r: zscore(out[r]) for r in REPS}
    S["combo"] = np.mean([S["joined"], S["cap_embmean"], S["tags"]], 0)
    dest = ROOT / "cache" / f"{tag}+{name}" / f"scores_{rw}.npz"
    dest.parent.mkdir(exist_ok=True)
    np.savez(dest, qids=np.array(qids), sound_ids=np.array(scorer.sids), **{k: v.astype(np.float32) for k, v in S.items()})

    trq = [qids[i] for i in train_rows]
    base = np.load(ROOT / "cache" / tag / f"scores_{rw}.npz")
    rank = lambda s: {q: [scorer.sids[j] for j in np.argsort(-s[i])[:10]] for i, q in zip(train_rows, trq)}
    msg = []
    for r in ("raw", "combo"):
        b = E.evaluate(rank(base[r]), qrels)[0]
        a = E.evaluate(rank(S[r]), qrels)[0]
        msg.append(f"{r} {b:.4f} -> {a:.4f}")
    print(f"{tag:30s} steps={steps} l2={l2} views={len(rws)} infer={infer} seeds={seeds} hn={hn}: "
          + "  ".join(msg) + f"   (OOF)  saved {dest.parent.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rewrites", default="Qwen3-8B")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--views", nargs="*", default=[], help="extra rewrite sets used as training views")
    ap.add_argument("--infer", default="base", choices=["base", "mean"], help="score with the base rewrites or the mean over views")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--name", default="adapt", help="output source is cache/<tag>+<name>/")
    ap.add_argument("--hn", type=float, default=0.0, help="weight of the judged-only (hard negative) loss")
    a = ap.parse_args()
    for tag in (CLAPS if a.all else a.model):
        run_model(tag, a.rewrites, a.steps, a.l2, a.lr, a.views, a.infer, a.seeds, a.name, a.hn)


if __name__ == "__main__":
    main()
