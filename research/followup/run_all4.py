"""Exp. 1-4 for every retrieval source, each variant paired with the clean set it was made from.

    source research/exp34/env.sh
    python research/followup/run_all4.py [audio] [video]

Clean sets: audio v1 for Exp. 1-2, audio v3 for Exp. 3-4, video_baseline for video.
Per condition and source: score, paired change and top-10 overlap with 95% bootstrap CIs and sign-flip p-values.
Fusion against its own components uses the fusion weights (audio 1/7 each, video 1 : 1 : 0.3); the unweighted
mean is kept next to it. Also checks Exp. 3/4 against research/results/exp34_<task>.json.
Writes results/all4_<task>.json. retrievers.py and metrics.py are used unchanged.
IRIE_RESEARCH: research folder, if this file is not inside it.  IRIE_EMB_CACHE: text-embedding cache folder.
"""
import difflib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("IRIE_RESEARCH", HERE.parent)).resolve()
OUT = HERE / "results"
sys.path.insert(0, str(RES))
import metrics as M  # noqa: E402
import retrievers as R  # noqa: E402

if os.environ.get("MSCLAP_PY"):
    R.MSCLAP_PY = Path(os.environ["MSCLAP_PY"])
if os.environ.get("IRIE_EMB_CACHE"):
    R.CACHE = Path(os.environ["IRIE_EMB_CACHE"])


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def st(d):
    return dict(zip(("mean", "lo", "hi"), M.paired_bootstrap(d)))


def flip_p(d, n=100000, seed=0):
    """Two-sided paired sign-flip test of a zero mean."""
    d = np.asarray(d, float)
    rng, obs, hit = np.random.default_rng(seed), abs(d.mean()), 0
    for _ in range(20):
        hit += (np.abs((rng.integers(0, 2, (n // 20, len(d))) * 2 - 1) @ d / len(d)) >= obs - 1e-12).sum()
    return float(hit / n)


def stp(d):
    return {**st(d), "p": flip_p(d)}


def holm(p):
    """{name: p} -> {name: Holm-adjusted p}"""
    out, run = {}, 0.0
    for k, name in enumerate(sorted(p, key=p.get)):
        run = max(run, (len(p) - k) * p[name])
        out[name] = min(1.0, run)
    return out


def words_changed(a, b):
    """% of the words of a that are not kept in b."""
    a, b = a.split(), b.split()
    return 100 * (1 - sum(m.size for m in difflib.SequenceMatcher(None, a, b, False).get_matching_blocks()) / len(a))


def run(task):
    labels, ret = M.load_labels(task), R.get(task)
    comps = list(ret.SOURCES) if task == "audio" else ["full", "caption", "bm25"]
    w = np.ones(7) / 7 if task == "audio" else np.array([1, 1, 0.3]) / 2.3
    wmean = lambda X: sum(a * X[s] for a, s in zip(w, comps))
    if task == "video":
        from rank_bm25 import BM25Okapi
        from retrieve import build_fields, tok
        tr = [tok(t) or ["<empty>"] for t in build_fields(ret.ids)["asr_en"]]
        n_empty = sum(t == ["<empty>"] for t in tr)
        bt = BM25Okapi(tr)

    def ev(texts, ids):
        S = ret.score(texts)
        if task == "audio":
            S["fused_no_msclap"] = np.mean([S[s] for s in ret.SOURCES if s != "msclap2023"], 0)
        else:
            S["bm25_transcript"] = np.stack([bt.get_scores(tok(t)) for t in texts])
        o = {}
        for s, m in S.items():
            top = R.topk(m, ret.ids, 10)
            o[s] = (np.array([M.metric(task, t, labels[q]) for t, q in zip(top, ids)]), top)
        return o

    Q = RES / "queries"
    clean = {"v1": "audio_baseline_v1", "v3": "audio_baseline"} if task == "audio" else {"video": "video_baseline"}
    C = {}
    for k, f in clean.items():
        r = read(Q / f"{f}.jsonl"); ids = [x["query_id"] for x in r]
        C[k] = (ids, {q: i for i, q in enumerate(ids)}, ev([x["baseline"] for x in r], ids), {x["query_id"]: x["baseline"] for x in r})
    b12, b34 = ("v1", "v3") if task == "audio" else ("video", "video")
    conds = []
    syn = read(Q / f"task1/{task}_syntax.jsonl")
    base_mismatch = sum(x["baseline"] != C[b12][3][x["query_id"]] for x in syn)
    conds.append(("exp1", "syntax", b12, [(x["query_id"], x["query"]) for x in syn]))
    status = {}
    for p in (10, 15, 20, 25):
        r = read(Q / f"task2/{task}_lexical_{p}.jsonl")
        status[p] = {s: sum(x["status"] == s for x in r) for s in {x["status"] for x in r}}
        conds.append(("exp2", str(p), b12, [(x["query_id"], x["lexical"]) for x in r]))
    for e, f, cs in (("exp3", "task3/{}_position", ("prefix", "middle", "suffix")), ("exp4", "task4/{}_intensity", ("50", "100", "200"))):
        r = read(Q / (f.format(task) + ".jsonl"))
        conds += [(e, c, b34, [(x["query_id"], x["query"]) for x in r if x["condition"] == c]) for c in cs]

    out = {"task": task, "metric": M.METRIC_NAME[task], "components": comps, "syntax_baseline_mismatches": base_mismatch,
           "lexical_status": status, "clean": {k: {"n": len(c[0]), **{s: float(v[0].mean()) for s, v in c[2].items()}} for k, c in C.items()}, "conditions": {}}
    if task == "video": out["empty_transcripts"] = n_empty
    ovf = {}
    for e, c, bk, qt in conds:
        ids = [q for q, _ in qt]; _, row, B, txt = C[bk]
        E = ev([t for _, t in qt], ids); ix = [row[q] for q in ids]
        D, O, res = {}, {}, {}
        for s, (v, top) in E.items():
            b = B[s][0][ix]; bt10 = [B[s][1][i] for i in ix]
            D[s] = v - b; O[s] = np.array([M.overlap10(t, u) for t, u in zip(top, bt10)])
            order = np.array([t != u for t, u in zip(top, bt10)])
            same = np.abs(D[s]) <= 1e-9
            res[s] = {"clean": float(b.mean()), "score": float(v.mean()), "delta": stp(D[s]), "overlap": st(O[s]),
                      "unchanged_score_share": float(same.mean()),
                      "unchanged_score_changed_set_share": float((same & (O[s] < 1)).mean()),
                      "unchanged_score_changed_order_share": float((same & order).mean())}
        ovf[(e, c)] = dict(zip(ids, O["fused"]))
        out["conditions"][f"{e}/{c}"] = {"clean_set": bk, "n": len(ids),
            "words_changed_pct": float(np.mean([words_changed(txt[q], t) for q, t in qt])), "identical_text": sum(t == txt[q] for q, t in qt), "sources": res,
            "a_fused_overlap_minus_weighted_components": st(O["fused"] - wmean(O)),
            "b_fused_delta_minus_weighted_components": st(D["fused"] - wmean(D)),
            "a_fused_overlap_minus_mean_components": st(O["fused"] - np.mean([O[s] for s in comps], 0)),
            "b_fused_delta_minus_mean_components": st(D["fused"] - np.mean([D[s] for s in comps], 0)),
            "c_fused_delta_minus_source": {s: st(D["fused"] - D[s]) for s in E if s != "fused"}}
    P, U, Mi = (ovf[("exp3", c)] for c in ("prefix", "suffix", "middle"))
    out["exp3_fused_overlap_prefix_minus_suffix"] = {"all": st([P[q] - U[q] for q in P]), "middle_queries": st([P[q] - U[q] for q in Mi])}
    fam = {k: c["sources"]["fused"]["delta"]["p"] for k, c in out["conditions"].items() if k.startswith("exp4")}
    out["exp4_fused_p"] = fam
    # sanity against the committed results
    ref, bad, n = json.load(open(RES / f"results/exp34_{task}.json")), [], 0
    for s, v in ref["baseline"].items():
        n += 1
        if abs(v["score"] - out["clean"][b34][s]) > 1e-6: bad.append(["clean", s, v["score"], out["clean"][b34][s]])
    for e, c, *_ in conds[5:]:
        for s, x in ref[e][c]["sources"].items():
            y = out["conditions"][f"{e}/{c}"]["sources"][s]
            for nm, u, w in [("score", x["score"], y["score"]), ("delta", x["delta"], y["delta"]["mean"]), ("lo", x["ci95"][0], y["delta"]["lo"]),
                             ("hi", x["ci95"][1], y["delta"]["hi"]), ("overlap", x["top10_overlap"], y["overlap"]["mean"])]:
                n += 1
                if abs(u - w) > 1e-6: bad.append([e, c, s, nm, u, w])
    out["sanity"] = {"values_compared": n, "differences": bad}
    OUT.mkdir(exist_ok=True)
    json.dump(out, open(OUT / f"all4_{task}.json", "w"), indent=1)
    print(task, "sanity:", n, "values compared with exp34 results,", len(bad), "differ", bad[:5], flush=True)
    return fam


if __name__ == "__main__":
    p = {}
    for t in sys.argv[1:] or ["audio", "video"]:
        p.update({f"{t} {k}": v for k, v in run(t).items()})
    if len(p) == 6:
        json.dump({"p": p, "p_holm": holm(p)}, open(OUT / "all4_exp4_holm.json", "w"), indent=1)
