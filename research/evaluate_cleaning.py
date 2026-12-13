"""Score the original and the cleaned version of every labelled query with the fixed retriever,
compare them per query, and choose the baseline query set for the four perturbation experiments.

Baseline (--baseline):
    clean (default)  every experiment starts from the clean query (team decision)
    original         use the unmodified query
    auto             clean if the mean paired change is > 0 and its 95% CI excludes 0, else original

Writes
    research/queries/<task>_baseline.jsonl   {"query_id", "baseline", "source", "original", "clean"}
    research/results/cleaning_<task>.json    all numbers below
    research/results/cleaning_<task>_per_query.csv

    python research/evaluate_cleaning.py --task audio
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import metrics as M
import retrievers as R

IRIE = Path(__file__).resolve().parent.parent
Q, RES = IRIE / "research" / "queries", IRIE / "research" / "results"
STOP = set("""a an the and or but of to in on at by for with from as is are was were be been it its this that
these those i me my we you your he she they them his her their our do does did can could would should will
not no so than too very just also any some into out up down over then there when where how all one""".split())


def content_words(t):
    return [w for w in re.findall(r"[a-z0-9']+", t.lower()) if w not in STOP]


def text_stats(rows):
    wo = np.array([len(r["original"].split()) for r in rows])
    wc = np.array([len(r["clean"].split()) for r in rows])
    novel, kept = [], []
    for r in rows:
        co, cc = set(content_words(r["original"])), content_words(r["clean"])
        novel.append(np.mean([w not in co for w in cc]) if cc else 0.0)  # words the LLM introduced
        kept.append(np.mean([w in set(cc) for w in co]) if co else 1.0)   # original words it kept
    return {"n": len(rows),
            "words_original_mean": float(wo.mean()), "words_original_median": float(np.median(wo)),
            "words_clean_mean": float(wc.mean()), "words_clean_median": float(np.median(wc)),
            "words_clean_max": int(wc.max()), "length_ratio_mean": float(np.mean(wc / wo)),
            "unchanged": int(sum(r["original"].strip() == r["clean"].strip() for r in rows)),
            "novel_content_word_rate_mean": float(np.mean(novel)),
            "queries_with_novel_words": int(sum(n > 0 for n in novel)),
            "original_content_words_kept_mean": float(np.mean(kept))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["audio", "video"], required=True)
    ap.add_argument("--baseline", choices=["clean", "original", "auto"], default="clean")
    ap.add_argument("--version", default="v1", help="v1 reads <task>_clean.jsonl; vN reads <task>_clean_vN.jsonl "
                    "and writes every output with the _vN suffix (the v1 baseline file is left untouched)")
    a = ap.parse_args()
    task, mname = a.task, M.METRIC_NAME[a.task]
    sfx = "" if a.version == "v1" else f"_{a.version}"

    rows = [json.loads(l) for l in open(Q / f"{task}_clean{sfx}.jsonl")]
    labels = M.load_labels(task)
    rows = [r for r in rows if r["query_id"] in labels]
    qids = [r["query_id"] for r in rows]

    ret = R.get(task)
    S = {v: ret.score([r[v] for r in rows]) for v in ["original", "clean"]}
    sources = [k for k in S["original"] if k != "fused"] + ["fused"]
    rank = {v: {s: R.topk(S[v][s], ret.ids, 100) for s in sources} for v in S}

    per_q = {v: {s: np.array([M.metric(task, rank[v][s][i], labels[q]) for i, q in enumerate(qids)])
                 for s in sources} for v in S}
    out = {"task": task, "metric": mname, "n_queries": len(qids), "text": text_stats(rows), "per_source": {}}
    print(f"\n== {task}: {len(qids)} labelled queries, {mname}")
    print(f"{'source':32s} original  clean    delta   95% CI")
    for s in sources:
        d = per_q["clean"][s] - per_q["original"][s]
        m, lo, hi = M.paired_bootstrap(d)
        out["per_source"][s] = {"original": float(per_q["original"][s].mean()), "clean": float(per_q["clean"][s].mean()),
                                "delta": m, "ci95": [lo, hi]}
        print(f"{s:32s} {per_q['original'][s].mean():.4f}   {per_q['clean'][s].mean():.4f}  {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    o, c = per_q["original"]["fused"], per_q["clean"]["fused"]
    d = c - o
    m, lo, hi = M.paired_bootstrap(d)
    ov = np.array([M.overlap10(rank["clean"]["fused"][i], rank["original"]["fused"][i]) for i in range(len(qids))])
    fused = {"original": float(o.mean()), "clean": float(c.mean()), "delta": m, "ci95": [lo, hi],
             "original_ci95": list(M.mean_ci(o)[1:]), "clean_ci95": list(M.mean_ci(c)[1:]),
             "wins": int((d > 1e-9).sum()), "ties": int((np.abs(d) <= 1e-9).sum()), "losses": int((d < -1e-9).sum()),
             "top10_overlap_mean": float(ov.mean()), "top10_overlap_ci95": list(M.mean_ci(ov)[1:])}
    if task == "video":
        for k in [1, 10, 40]:
            for v in ["original", "clean"]:
                fused[f"R@{k}_{v}"] = float(np.mean([labels[q] in rank[v]["fused"][i][:k] for i, q in enumerate(qids)]))
    auto = "clean" if (m > 0 and lo > 0) else "original"
    choice = auto if a.baseline == "auto" else a.baseline
    fused["baseline_choice"] = choice
    fused["baseline_mode"] = a.baseline
    fused["auto_rule_choice"] = auto
    fused["auto_rule"] = "clean iff mean paired delta > 0 and its 95% CI excludes 0; otherwise original"
    out["fused"] = fused
    print(f"\nfused: original {o.mean():.4f}  clean {c.mean():.4f}  delta {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
          f"W/T/L {fused['wins']}/{fused['ties']}/{fused['losses']}  top-10 overlap {ov.mean():.3f}")
    print("text:", json.dumps(out["text"]))
    print(f"-> baseline for the perturbation experiments: {choice.upper()} (mode {a.baseline}; auto rule would pick {auto})")

    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / f"cleaning_{task}{sfx}.json", "w"), indent=1)
    with open(RES / f"cleaning_{task}{sfx}_per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", f"{mname}_original", f"{mname}_clean", "delta", "top10_overlap", "original", "clean"])
        for i, r in enumerate(rows):
            w.writerow([r["query_id"], f"{o[i]:.4f}", f"{c[i]:.4f}", f"{d[i]:+.4f}", f"{ov[i]:.1f}", r["original"], r["clean"]])
    with open(Q / f"{task}_baseline{sfx}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"query_id": r["query_id"], "baseline": r[choice], "source": choice,
                                "original": r["original"], "clean": r["clean"]}, ensure_ascii=False) + "\n")
    print("wrote", RES / f"cleaning_{task}{sfx}.json", "and", Q / f"{task}_baseline{sfx}.jsonl")


if __name__ == "__main__":
    main()
