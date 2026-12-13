"""Recomputes every number used in the report from the cached features, and writes results/analysis.json.

Sections: corpus statistics, first-stage baselines and fusions, cross-validated first stage, VLM reranking
(K, alpha, second pass, HyDE candidates), cross-validated reranking, paired bootstrap CIs, error analysis.

All "labelled" numbers use the 166 train+dev queries. "in-sample" means the setting was chosen on the same
166 queries. "OOF" means 5-fold cross-validation over the 166 queries (seed 0): each query is scored with the
setting chosen on the other four folds. "train->dev" means chosen on the 106 train queries, scored on dev.

Usage (irie env, GPU for query encoding):  python src/analysis.py
"""
import itertools
import json
import os
import statistics as st

import numpy as np
from rank_bm25 import BM25Okapi

import baseline_asr as B
import retrieve as R
from common import FEAT, ROOT, asr_text, caption_text, load_ids, load_queries

OUT = os.path.join(ROOT, "results")
RNG = np.random.default_rng(0)
N_BOOT = 10000


# ---------------------------------------------------------------- helpers
def ranks_from_scores(M, qs, idx):
    """1-based rank of the answer for each query (ties broken pessimistically)."""
    a = np.array([idx[q["answer"]] for q in qs])
    sa = M[np.arange(len(qs)), a]
    return (M > sa[:, None]).sum(1) + (M == sa[:, None]).sum(1)


def ranks_from_lists(R_, qs):
    return np.array([R_[q["query_id"]].index(q["answer"]) + 1 if q["answer"] in R_[q["query_id"]] else 10**6
                     for q in qs])


def rr10(r):
    r = np.asarray(r)
    return np.where(r <= 10, 1.0 / r, 0.0)


def summ(r, mask=None):
    r = np.asarray(r) if mask is None else np.asarray(r)[mask]
    return {"MRR@10": round(float(rr10(r).mean()), 4), "R@1": round(float((r <= 1).mean()), 4),
            "R@10": round(float((r <= 10).mean()), 4), "R@40": round(float((r <= 40).mean()), 4), "n": int(len(r))}


def by_split(r, split):
    r = np.asarray(r)
    return {"train": summ(r, split == "train"), "dev": summ(r, split == "dev"), "all": summ(r)}


def boot(ra, rb):
    """Paired bootstrap over queries of MRR@10(b) - MRR@10(a)."""
    d = rr10(rb) - rr10(ra)
    n = len(d)
    bs = d[RNG.integers(0, n, size=(N_BOOT, n))].mean(1)
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                                         round(float(np.percentile(bs, 97.5)), 4)],
            "p_le_0": round(float((bs <= 0).mean()), 4)}


def folds(n, k=5):
    perm = np.random.default_rng(0).permutation(n)
    return [perm[i::k] for i in range(k)]


def cv_select(cands_ranks, n, k=5):
    """cands_ranks: dict setting -> rank array over all queries. Returns OOF ranks and chosen settings."""
    oof = np.zeros(n, dtype=np.int64)
    chosen = []
    keys = list(cands_ranks)
    for te in folds(n, k):
        tr = np.setdiff1d(np.arange(n), te)
        best = max(keys, key=lambda s: (rr10(cands_ranks[s][tr]).mean(), -keys.index(s)))
        oof[te] = cands_ranks[best][te]
        chosen.append(str(best))
    return oof, chosen


def choose(cands_ranks, mask):
    keys = list(cands_ranks)
    return max(keys, key=lambda s: (rr10(cands_ranks[s][mask]).mean(), -keys.index(s)))


# ---------------------------------------------------------------- rerank helpers
def load_cands(prefix_dir, split):
    return json.load(open(os.path.join(FEAT, prefix_dir, f"cands_{split}.json")))


def load_rr(tag, split):
    p = os.path.join(FEAT, "rerank", f"{tag}_{split}.jsonl")
    return {(r["query_id"], r["video_id"]): r["score"] for r in map(json.loads, open(p))}


def rerank_lists(cands, rr, k, alpha, extras=(), top_n=0):
    out = {}
    for q in cands:
        qid, top, sc = q["query_id"], q["cands"][:k], q["scores"][:k]
        mu, sd = st.mean(q["scores"]), st.pstdev(q["scores"]) + 1e-6
        z = {v: (s - mu) / sd for v, s in zip(top, sc)}
        f = {v: rr[(qid, v)] + alpha * z[v] for v in top}
        order = sorted(top, key=f.get, reverse=True)
        if extras and top_n:
            head = order[:top_n]
            # second-pass scores exist for the top-5 of (K=40, alpha=0.5); other settings may miss a few
            # pairs, in which case the query keeps its pass-1 order (same behaviour as fuse_rerank.py)
            if all((qid, v) in e for e in extras for v in head):
                g = {v: st.mean([rr[(qid, v)]] + [e[(qid, v)] for e in extras]) + alpha * z[v] for v in head}
                order = sorted(head, key=g.get, reverse=True) + order[top_n:]
        out[qid] = order + q["cands"][k:]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    ids = load_ids()
    idx = {v: i for i, v in enumerate(ids)}
    L = load_queries("train") + load_queries("dev")
    split = np.array(["train"] * 106 + ["dev"] * 60)
    n = len(L)

    # ------------------------------------------------ corpus / query statistics
    durs, langs, nospeech_raw = [], {}, 0
    for v in ids:
        r = json.load(open(os.path.join(FEAT, "asr", v + ".json")))
        durs.append(r["duration"])
        if not r["segments"]:
            nospeech_raw += 1
        else:
            langs[r["language"]] = langs.get(r["language"], 0) + 1
    en_txt = {v: asr_text(v)[0] for v in ids}
    caps = {v: caption_text(v) for v in ids}
    capw = [len(caps[v].split()) for v in ids]
    qw = {s: [len(q["query"].split()) for q in load_queries(s)] for s in ["train", "dev", "test"]}
    res["corpus"] = {
        "videos": len(ids), "hours": round(sum(durs) / 3600, 1), "dur_median": round(float(np.median(durs)), 1),
        "dur_min": round(min(durs), 1), "dur_max": round(max(durs), 1),
        "no_speech_whisper": nospeech_raw, "usable_speech": sum(bool(t) for t in en_txt.values()),
        "lang_top": sorted(langs.items(), key=lambda x: -x[1])[:8], "n_langs": len(langs),
        "caption_words_mean": round(float(np.mean(capw)), 1),
        "query_words": {s: [min(w), round(float(np.mean(w)), 1), max(w)] for s, w in qw.items()},
        "answers_without_speech": {s: sum(not en_txt[q["answer"]] for q in load_queries(s)) for s in ["train", "dev"]},
    }
    print(json.dumps(res["corpus"], indent=1))

    # ------------------------------------------------ first-stage scores
    fields = R.build_fields(ids)
    sc = R.Scorer("Qwen/Qwen3-Embedding-4B", ids, fields)
    S = sc.scores(L)
    # step-1 ASR baseline exactly as in baseline_asr.py (its own instruction, max over en/orig, -1 if no speech)
    z = np.load(os.path.join(FEAT, "emb", "asr_Qwen3-Embedding-4B.npz"))
    Qa = sc.model.encode([q["query"] for q in L], prompt=f"Instruct: {B.TASK}\nQuery: ", normalize_embeddings=True)
    has = np.array([bool(en_txt[v]) for v in ids])
    Sasr = np.maximum(Qa @ z["en"].T, Qa @ z["orig"].T)
    Sasr[:, ~has] = -1
    bm_asr = BM25Okapi([R.tok(en_txt[v]) or ["<empty>"] for v in ids])
    bm_cap = BM25Okapi([R.tok(caps[v]) or ["<empty>"] for v in ids])
    S["asr_bm25"] = np.stack([bm_asr.get_scores(R.tok(q["query"])) for q in L])
    S["asr_bm25"][:, ~has] = -1
    S["asr_dense"] = Sasr
    S["cap_bm25"] = np.stack([bm_cap.get_scores(R.tok(q["query"])) for q in L])
    Qn = sc.model.encode([q["query"] for q in L], normalize_embeddings=True)  # no instruction
    S["full_noinstr"] = Qn @ sc.D["full"].T
    zs = {k: R.zscore(v) for k, v in S.items()}

    base = {
        "asr_bm25": S["asr_bm25"], "asr_dense": S["asr_dense"],
        "cap_bm25": S["cap_bm25"], "full_bm25": S["bm25"],
        "cap_dense": S["caption"], "full_dense": S["full"], "full_dense_noinstr": S["full_noinstr"],
        "hyde_query_full": S["hq_full"], "hyde_doc_full": S["hd_full"], "hyde_bm25": S["hbm25"],
        "fuse_full+cap": zs["full"] + zs["caption"],
        "fuse_full+cap+bm25": zs["full"] + zs["caption"] + 0.3 * zs["bm25"],
        "fuse_full+cap+bm25+asr": zs["full"] + zs["caption"] + 0.3 * zs["bm25"] + 0.5 * zs["asr_dense"],
        "fuse_hyde": zs["full"] + zs["caption"] + 0.3 * zs["bm25"] + 0.5 * (zs["hd_full"] + zs["hd_caption"])
                     + 0.15 * zs["hbm25"],
    }
    ranks = {k: ranks_from_scores(M, L, idx) for k, M in base.items()}
    res["first_stage"] = {k: by_split(r, split) for k, r in ranks.items()}
    res["random_mrr10"] = round(sum(1 / r for r in range(1, 11)) / len(ids), 4)
    for k, v in res["first_stage"].items():
        print(f"{k:24s} train {v['train']['MRR@10']:.4f} dev {v['dev']['MRR@10']:.4f} all {v['all']['MRR@10']:.4f}"
              f"  R@40 {v['all']['R@40']:.3f}")

    # grid over first-stage fusion weights (same grid as during development) -> in-sample / OOF / train->dev
    grid = {}
    asr_mx = R.zscore(np.maximum(S["asr_en"], S["asr_orig"]))
    for wf, wc, wa, wb in itertools.product([0, 0.5, 1], [0, 0.5, 1], [0, 0.15, 0.3], [0, 0.15, 0.3, 0.5]):
        if wf == wc == 0:
            continue
        M = wf * zs["full"] + wc * zs["caption"] + wa * asr_mx + wb * zs["bm25"]
        grid[(wf, wc, wa, wb)] = ranks_from_scores(M, L, idx)
    oof, chosen = cv_select(grid, n)
    tr_best = choose(grid, split == "train")
    res["first_stage_tuning"] = {
        "grid_size": len(grid),
        "in_sample_best": str(choose(grid, np.ones(n, bool))),
        "in_sample": summ(grid[choose(grid, np.ones(n, bool))]),
        "oof": by_split(oof, split), "oof_chosen": chosen,
        "train_to_dev": {"chosen": str(tr_best), "dev": summ(grid[tr_best], split == "dev")},
    }
    print("first-stage tuning", json.dumps(res["first_stage_tuning"], indent=1))

    # ------------------------------------------------ reranking
    cands = {s: load_cands("cands_v1", s) for s in ["train", "dev"]}
    rr = {s: load_rr("qwen3vl8b", s) for s in ["train", "dev"]}
    f64 = {s: load_rr("f64", s) for s in ["train", "dev"]}
    p2 = {s: load_rr("p2", s) for s in ["train", "dev"]}

    def rr_ranks(k, a, extra=None, top_n=0, cdir="cands_v1"):
        out = {}
        for s in ["train", "dev"]:
            cs = cands[s] if cdir == "cands_v1" else load_cands(cdir, s)
            ex = [] if extra is None else [e[s] for e in extra]
            out.update(rerank_lists(cs, rr[s], k, a, ex, top_n))
        return ranks_from_lists(out, L)

    alphas = [0, 0.5, 1, 1.5, 2, 3, 4]
    Ks = [10, 20, 30, 40]
    rgrid = {(k, a): rr_ranks(k, a) for k in Ks for a in alphas}
    res["rerank_grid"] = {f"K={k},alpha={a}": by_split(r, split) for (k, a), r in rgrid.items()}
    first_v1 = ranks_from_lists({q["query_id"]: q["cands"] for s in cands for q in cands[s]}, L)
    res["rerank_first_stage_cands_v1"] = by_split(first_v1, split)
    for k in Ks:
        print(f"K={k}: alone {by_split(rgrid[(k, 0)], split)['all']['MRR@10']:.4f}  a=0.5 "
              f"{by_split(rgrid[(k, 0.5)], split)['all']['MRR@10']:.4f}")
    oof_r, chosen_r = cv_select(rgrid, n)
    tr_r = choose(rgrid, split == "train")
    res["rerank_tuning"] = {"oof": by_split(oof_r, split), "oof_chosen": chosen_r,
                            "train_to_dev": {"chosen": str(tr_r), "dev": summ(rgrid[tr_r], split == "dev")}}

    # second pass on top-5 of (K=40, alpha=0.5)
    sp = {}
    for name, ex in [("f64", [f64]), ("p2", [p2]), ("f64+p2", [f64, p2])]:
        for a in alphas:
            sp[(name, a)] = rr_ranks(40, a, ex, 5)
    res["second_pass"] = {f"{nm},alpha={a}": by_split(r, split) for (nm, a), r in sp.items()}
    # OOF for the final configuration family: (K, alpha) for pass 1 fixed grid + f64 second pass alpha
    fam = dict(rgrid)
    fam.update({("f64", a): sp[("f64", a)] for a in alphas})
    oof_f, chosen_f = cv_select(fam, n)
    tr_f = choose(fam, split == "train")
    res["final_tuning"] = {"oof": by_split(oof_f, split), "oof_chosen": chosen_f,
                           "train_to_dev": {"chosen": str(tr_f), "dev": summ(fam[tr_f], split == "dev")}}

    # HyDE candidates, reranked with the same pass-1 scores
    hy = rr_ranks(40, 0.5, cdir="cands_hyde")
    res["hyde_rerank_k40_a0.5"] = by_split(hy, split)
    res["hyde_first_stage_cands"] = by_split(ranks_from_lists(
        {q["query_id"]: q["cands"] for s in ["train", "dev"] for q in load_cands("cands_hyde", s)}, L), split)

    final = sp[("f64", 0.5)]
    k40 = rgrid[(40, 0.5)]
    res["final"] = by_split(final, split)
    print("final", res["final"])

    # ------------------------------------------------ paired bootstrap
    pairs = {
        "asr_dense -> fuse_full+cap+bm25": (ranks["asr_dense"], ranks["fuse_full+cap+bm25"]),
        "cap_dense -> fuse_full+cap+bm25": (ranks["cap_dense"], ranks["fuse_full+cap+bm25"]),
        "fuse_full+cap+bm25 -> +asr": (ranks["fuse_full+cap+bm25"], ranks["fuse_full+cap+bm25+asr"]),
        "fuse_full+cap+bm25 -> hyde": (ranks["fuse_full+cap+bm25"], ranks["fuse_hyde"]),
        "first stage -> rerank K=20 a=0.5": (first_v1, rgrid[(20, 0.5)]),
        "first stage -> rerank K=40 a=0.5": (first_v1, k40),
        "rerank alone K=40 -> + first stage a=0.5": (rgrid[(40, 0)], k40),
        "K=20 -> K=40 (a=0.5)": (rgrid[(20, 0.5)], k40),
        "K=40 -> + f64 second pass": (k40, final),
        "K=40 -> + p2 second pass": (k40, sp[("p2", 0.5)]),
        "K=40 -> HyDE candidates K=40": (k40, hy),
        "first stage -> final": (first_v1, final),
        "asr_dense -> final": (ranks["asr_dense"], final),
    }
    res["bootstrap"] = {k: boot(a, b) for k, (a, b) in pairs.items()}
    for k, v in res["bootstrap"].items():
        print(f"{k:45s} {v}")

    # ------------------------------------------------ error analysis (final system, in-sample)
    ans_speech = np.array([bool(en_txt[q["answer"]]) for q in L])
    ans_lang = []
    for q in L:
        r = json.load(open(os.path.join(FEAT, "asr", q["answer"] + ".json")))
        ans_lang.append("none" if not en_txt[q["answer"]] else ("en" if r["language"] == "en" else "other"))
    ans_lang = np.array(ans_lang)
    qlen = np.array([len(q["query"].split()) for q in L])
    groups = {
        "answer has speech": ans_speech, "answer has no speech": ~ans_speech,
        "speech in English": ans_lang == "en", "speech in other language": ans_lang == "other",
        "query < 15 words": qlen < 15, "query 15-29 words": (qlen >= 15) & (qlen < 30), "query >= 30 words": qlen >= 30,
    }
    res["error_groups"] = {}
    for g, m in groups.items():
        res["error_groups"][g] = {"n": int(m.sum()), "asr_dense": summ(ranks["asr_dense"], m)["MRR@10"],
                                  "first_stage": summ(first_v1, m)["MRR@10"], "final": summ(final, m)["MRR@10"]}
    res["final_rank_buckets"] = {
        "1": int((final == 1).sum()), "2-3": int(((final >= 2) & (final <= 3)).sum()),
        "4-10": int(((final >= 4) & (final <= 10)).sum()), "11-40": int(((final >= 11) & (final <= 40)).sum()),
        ">40": int((final > 40).sum()),
        "first_stage_rank>40": int((first_v1 > 40).sum()),
    }
    # similarity of wrong top-1 to the answer (caption embeddings) vs random pairs
    D = sc.D["caption"]
    fl = {}
    for s in ["train", "dev"]:
        fl.update(rerank_lists(cands[s], rr[s], 40, 0.5, [f64[s]], 5))
    wrong = [(fl[q["query_id"]][0], q["answer"]) for q, r in zip(L, final) if r > 1]
    cos_wrong = [float(D[idx[a]] @ D[idx[b]]) for a, b in wrong]
    rp = RNG.integers(0, len(ids), size=(5000, 2))
    cos_rand = float(np.mean([D[i] @ D[j] for i, j in rp if i != j]))
    res["confusions"] = {"n_wrong_top1": len(wrong), "cos_wrong_top1_to_answer": round(float(np.mean(cos_wrong)), 3),
                         "cos_random_pairs": round(cos_rand, 3),
                         "examples": [{"query": q["query"], "rank": int(r)} for q, r in zip(L, final) if r > 1]}
    # reranker behaviour on candidate pairs (K=40)
    pos, neg, auc = [], [], []
    for s in ["train", "dev"]:
        for q in cands[s]:
            sc_ = [(v, rr[s][(q["query_id"], v)]) for v in q["cands"][:40]]
            p = [x for v, x in sc_ if v == q["answer"]]
            ng = [x for v, x in sc_ if v != q["answer"]]
            pos += p
            neg += ng
            if p:
                auc.append(np.mean([p[0] > x for x in ng]))
    res["judge"] = {"pos_yes_rate": round(float(np.mean(np.array(pos) > 0)), 3),
                    "neg_yes_rate": round(float(np.mean(np.array(neg) > 0)), 3),
                    "pos_mean_logit": round(float(np.mean(pos)), 2), "neg_mean_logit": round(float(np.mean(neg)), 2),
                    "within_query_auc": round(float(np.mean(auc)), 4), "n_pos": len(pos), "n_neg": len(neg)}
    print(json.dumps({k: res[k] for k in ["error_groups", "final_rank_buckets", "judge"]}, indent=1))
    print("confusions", res["confusions"]["n_wrong_top1"], res["confusions"]["cos_wrong_top1_to_answer"],
          res["confusions"]["cos_random_pairs"])

    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=1, default=str)
    print("wrote", os.path.join(OUT, "analysis.json"))


if __name__ == "__main__":
    main()
