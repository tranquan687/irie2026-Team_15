"""Exp. 3 / Exp. 4 evaluation against the clean baseline, with the fixed retrievers.

    source research/exp34/env.sh
    python research/exp34/run_eval.py --task audio [--baseline-only]

1. Scores the baseline queries and stops if the fused score is more than --tol away from the
   score in research/README.md (audio 0.291 nDCG@10, video 0.725 MRR@10).
2. Scores every variant. Per condition and source: mean score, paired change against the baseline
   with a 95% bootstrap CI, W/T/L and top-10 overlap. Audio also gets `fused_no_msclap`, compared
   with its own baseline, because MS-CLAP cuts text at 77 tokens.
3. Exp. 3: all three positions on multi-sentence queries; prefix vs suffix on all queries.
4. GPT-2 token counts per condition and the share over 74.
Writes research/results/exp34_<task>.json, exp34_<task>_per_query.csv.
retrievers.py and metrics.py are used unchanged; only MSCLAP_PY is set here.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RES))
import metrics as M  # noqa: E402
import retrievers as R  # noqa: E402

if os.environ.get("MSCLAP_PY"):
    R.MSCLAP_PY = Path(os.environ["MSCLAP_PY"])

EXPECTED = {"audio": 0.291, "video": 0.725}
POSITIONS, RATES = ["prefix", "middle", "suffix"], ["0", "50", "100", "200"]
TOKEN_LIMIT = 74


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def stat(d):
    m, lo, hi = M.paired_bootstrap(d)
    return {"delta": m, "ci95": [lo, hi], "wins": int((d > 1e-9).sum()),
            "ties": int((np.abs(d) <= 1e-9).sum()), "losses": int((d < -1e-9).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["audio", "video"], required=True)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--baseline-only", action="store_true")
    a = ap.parse_args()
    task = a.task
    labels = M.load_labels(task)
    base = read(RES / "queries" / f"{task}_baseline.jsonl")
    qids = [r["query_id"] for r in base]
    row = {q: i for i, q in enumerate(qids)}
    assert all(q in labels for q in qids), "queries without labels"
    ret = R.get(task)

    def evaluate(texts, ids):
        """-> {source: (score per query, top-10 list per query)}, raw score matrices"""
        S = ret.score(texts)
        if task == "audio":
            S["fused_no_msclap"] = np.mean([S[s] for s in ret.SOURCES if s != "msclap2023"], 0)
        out = {}
        for s, m in S.items():
            top = R.topk(m, ret.ids, 10)
            out[s] = (np.array([M.metric(task, t, labels[q]) for t, q in zip(top, ids)]), top)
        return out, S

    B, SB = evaluate([r["baseline"] for r in base], qids)
    got = float(B["fused"][0].mean())
    print(f"{task} baseline {M.METRIC_NAME[task]} = {got:.4f} (expected {EXPECTED[task]}), n = {len(qids)}")
    for s in B:
        print(f"  {s:32s} {B[s][0].mean():.4f}")
    if abs(got - EXPECTED[task]) > a.tol:
        sys.exit(f"STOP: baseline differs from the expected score by more than {a.tol}; variants not scored.")
    if a.baseline_only:
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    out = {"task": task, "metric": M.METRIC_NAME[task], "n_queries": len(qids),
           "baseline": {s: {"score": float(B[s][0].mean()), "ci95": list(M.mean_ci(B[s][0])[1:])} for s in B}}
    per_query, bm25 = [], {}

    def run(exp, path, conditions):
        rows = read(path)
        res, scores, overlaps, tokens = {}, {}, {}, {}
        for c in conditions:
            rs = [r for r in rows if r["condition"] == c]
            ids = [r["query_id"] for r in rs]
            ix = np.array([row[q] for q in ids])
            E, S = evaluate([r["query"] for r in rs], ids)
            bm25[(exp, c)] = (ix, S["bm25"])
            nt = np.array([len(tok.encode(r["query"])) for r in rs])
            res[c] = {"n": len(rs), "added_words_mean": float(np.mean([r["added_words"] for r in rs])),
                      "gpt2_tokens_mean": float(nt.mean()), "gpt2_tokens_max": int(nt.max()),
                      f"share_over_{TOKEN_LIMIT}_tokens": float((nt > TOKEN_LIMIT).mean()), "sources": {}}
            scores[c], overlaps[c] = {}, {}
            tokens[c] = np.full(len(qids), np.nan)
            tokens[c][ix] = nt
            for s, (v, top) in E.items():
                b = B[s][0][ix]
                ov = np.array([M.overlap10(t, B[s][1][i]) for t, i in zip(top, ix)])
                res[c]["sources"][s] = {"score": float(v.mean()), "baseline_same_queries": float(b.mean()),
                                        **stat(v - b), "top10_overlap": float(ov.mean()),
                                        "top10_overlap_ci95": list(M.mean_ci(ov)[1:])}
                full = np.full(len(qids), np.nan)
                full[ix] = v
                scores[c][s] = full
                overlaps[c][s] = np.full(len(qids), np.nan)
                overlaps[c][s][ix] = ov
                if s in ("fused", "fused_no_msclap"):
                    per_query.extend([exp, c, s, q, rs[k]["n_sentences"], rs[k]["clean_words"], rs[k]["added_words"],
                                      int(nt[k]), f"{b[k]:.6f}", f"{v[k]:.6f}", f"{v[k] - b[k]:+.6f}", f"{ov[k]:.1f}"]
                                     for k, q in enumerate(ids))
        return res, scores, overlaps, tokens

    e3, s3, o3, t3 = run("exp3", RES / "queries" / "task3" / f"{task}_position.jsonl", POSITIONS)
    multi = ~np.isnan(s3["middle"]["fused"])
    # BM25 is a bag of words, so moving the distractor must not change it (up to float summation order).
    ip, bp = bm25[("exp3", "prefix")]
    for c in ["middle", "suffix"]:
        ix, m = bm25[("exp3", c)]
        ref = bp[[int(np.where(ip == i)[0][0]) for i in ix]]
        assert np.allclose(m, ref, atol=1e-3), f"BM25 changed with position ({c})"
    cmp3 = {"n_all": len(qids), "n_multi_sentence": int(multi.sum())}
    for s in B:
        b = B[s][0]
        pre, mid, suf = (s3[c][s] for c in POSITIONS)
        cmp3[s] = {"prefix_minus_suffix_all": stat(pre - suf),
                   "multi_sentence": {"baseline": float(b[multi].mean()),
                                      **{c: {"score": float(s3[c][s][multi].mean()), **stat((s3[c][s] - b)[multi]),
                                             "top10_overlap": float(o3[c][s][multi].mean()),
                                             "top10_overlap_ci95": list(M.mean_ci(o3[c][s][multi])[1:]),
                                             f"share_over_{TOKEN_LIMIT}_tokens":
                                                 float((t3[c][multi] > TOKEN_LIMIT).mean())}
                                         for c in POSITIONS},
                                      "prefix_minus_suffix": stat((pre - suf)[multi]),
                                      "prefix_minus_middle": stat((pre - mid)[multi]),
                                      "middle_minus_suffix": stat((mid - suf)[multi])}}
    e4, s4, _, _ = run("exp4", RES / "queries" / "task4" / f"{task}_intensity.jsonl", RATES)
    assert np.allclose(s4["0"]["fused"], B["fused"][0]), "0% noise must equal the baseline"
    steps4 = {s: {f"{hi}_minus_{lo}": stat(s4[hi][s] - s4[lo][s]) for lo, hi in zip(RATES, RATES[1:])} for s in B}
    out.update({"exp3": e3, "exp3_position_comparison": cmp3, "exp4": e4, "exp4_steps": steps4,
                "bm25_position_invariant": True})

    (RES / "results").mkdir(exist_ok=True)
    json.dump(out, open(RES / "results" / f"exp34_{task}.json", "w"), indent=1)
    with open(RES / "results" / f"exp34_{task}_per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "condition", "fusion", "query_id", "n_sentences", "clean_words", "added_words",
                    "gpt2_tokens", "baseline", "score", "delta", "top10_overlap"])
        w.writerows(per_query)
    for name, e in [("exp3", e3), ("exp4", e4)]:
        for c, r in e.items():
            for s in ["fused", "fused_no_msclap"]:
                if s in r["sources"]:
                    x = r["sources"][s]
                    print(f"{name} {c:7s} {s:16s} n={r['n']:3d} score {x['score']:.4f}  delta {x['delta']:+.4f} "
                          f"[{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]  overlap {x['top10_overlap']:.3f}  "
                          f">{TOKEN_LIMIT} tok {r[f'share_over_{TOKEN_LIMIT}_tokens']:.0%}")
    print("wrote", RES / "results" / f"exp34_{task}.json")


if __name__ == "__main__":
    main()
