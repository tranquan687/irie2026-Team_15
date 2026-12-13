"""Step 3b: combine VLM rerank scores with first-stage scores, evaluate, write submission.

Stage 1 (top-k):  s(q, v) = rerank_logit(q, v) + alpha * z(first_stage)(q, v)
Stage 2 (top-n of stage 1, optional, --extra tags): the rerank logit is replaced by the mean of the
logits from the base pass and every extra pass (e.g. more frames, other prompt), then re-sorted.
Candidates below k keep their first-stage order.

Usage:
  python src/fuse_rerank.py --k 40 [--extra tagA,tagB --top-n 5] [--alpha A] [--submit]
  python src/fuse_rerank.py --k 40 --dump-top 5      # write features/top5_<split>.json for stage 2
"""
import argparse
import json
import os
import statistics as st

from common import FEAT, ROOT, evaluate, load_queries, write_submission


def load_rr(split, tag):
    p = os.path.join(FEAT, "rerank", f"{tag}_{split}.jsonl")
    rr = {}
    if os.path.exists(p):
        for r in map(json.loads, open(p)):
            rr[(r["query_id"], r["video_id"])] = r["score"]
    return rr


def load(split, tag, extra=()):
    cands = json.load(open(os.path.join(FEAT, f"cands_{split}.json")))
    return cands, load_rr(split, tag), [load_rr(split, t) for t in extra]


def rerank(cands, rr, k, alpha, extras=(), top_n=0):
    out, scores = {}, {}
    for q in cands:
        qid = q["query_id"]
        top, sc = q["cands"][:k], q["scores"][:k]
        if not all((qid, v) in rr for v in top):
            continue  # not (fully) reranked yet
        mu, sd = st.mean(q["scores"]), st.pstdev(q["scores"]) + 1e-6
        z = {v: (s - mu) / sd for v, s in zip(top, sc)}
        f = {v: rr[(qid, v)] + alpha * z[v] for v in top}
        order = sorted(top, key=f.get, reverse=True)
        if extras and top_n:
            head = order[:top_n]
            if all((qid, v) in e for e in extras for v in head):
                g = {v: st.mean([rr[(qid, v)]] + [e[(qid, v)] for e in extras]) + alpha * z[v] for v in head}
                order = sorted(head, key=g.get, reverse=True) + order[top_n:]
        out[qid] = order + q["cands"][k:]
        scores[qid] = f
    return out, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--tag", default="qwen3vl8b")
    ap.add_argument("--extra", default="", help="comma-separated tags of second-pass rerank runs")
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--dump-top", type=int, default=0)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    extra = [t for t in args.extra.split(",") if t]

    lab = {s: load(s, args.tag, extra) for s in ["train", "dev"]}
    grid = [0, 0.5, 1, 1.5, 2, 3, 4, 1e6]  # 1e6 == first stage only
    best = None
    for a in grid:
        line, tot, n = [], 0.0, 0
        for s, (cands, rr, ex) in lab.items():
            R, _ = rerank(cands, rr, args.k, a, ex, args.top_n)
            qs = [q for q in load_queries(s) if q["query_id"] in R]
            if not qs:
                continue
            m = evaluate(R, qs)
            line.append(f"{s}({len(qs)}) MRR {m['MRR@10']:.4f} R@1 {m['R@1']:.3f}")
            tot += m["MRR@10"] * len(qs)
            n += len(qs)
        if n:
            print(f"alpha={a:<6g} " + " | ".join(line) + f" | all {tot / n:.4f}")
            if best is None or tot / n > best[0]:
                best = (tot / n, a)
    alpha = args.alpha if args.alpha is not None else best[1]
    print("chosen alpha", alpha)

    if args.dump_top:
        for s in ["train", "dev", "test"]:
            cands, rr, _ = load(s, args.tag)
            R, F = rerank(cands, rr, args.k, alpha)
            out = [{**{k: v for k, v in q.items() if k not in ("cands", "scores")},
                    "cands": R[q["query_id"]][: args.dump_top],
                    "scores": [F[q["query_id"]][v] for v in R[q["query_id"]][: args.dump_top]]}
                   for q in cands if q["query_id"] in R]
            p = os.path.join(FEAT, f"top{args.dump_top}_{s}.json")
            json.dump(out, open(p, "w"))
            print("wrote", p, len(out))

    if args.submit:
        cands, rr, ex = load("test", args.tag, extra)
        R, _ = rerank(cands, rr, args.k, alpha, ex, args.top_n)
        qs = load_queries("test")
        missing = [q["query_id"] for q in qs if q["query_id"] not in R]
        assert not missing, f"{len(missing)} test queries not reranked"
        name = f"rerank_{args.tag}_k{args.k}" + (f"_top{args.top_n}_{'_'.join(extra)}" if extra else "")
        p = os.path.join(ROOT, "submissions", name + ".csv")
        write_submission(R, qs, p)
        print("wrote", p)


if __name__ == "__main__":
    main()
