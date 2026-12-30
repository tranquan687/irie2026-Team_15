"""Follow-up checks for Exp. 4 (all use the same retrievers, clean queries and labels as Exp. 4).

    source research/exp34/env.sh
    python research/followup/run_followup.py [audio] [video]

1. Noise in front of the query at 50/100/200%, next to the original noise at the end.
2. 200% noise with seeds 2026, 2027 and 2028, front and end.
3. 200% noise at the end from two other distractor pools (exploratory).
4. Audio only: LAION CLAP text cut at its 77 trained tokens, position-embedding check, how many queries are cut,
   share of unjudged clips in the top 10, and the 200% level on clean version v1.
Writes results/followup_<task>.json.
"""
import json
import sys

import numpy as np

from run_all4 import M, OUT, R, RES, read, st, stp
from followup_variants import POOLS, noise, variants

RATES, SEEDS = (50, 100, 200), (2026, 2027, 2028)


def run(task):
    ret, lab = R.get(task), M.load_labels(task)
    base = read(RES / "queries" / f"{task}_baseline.jsonl")
    ids, txt = [r["query_id"] for r in base], [r["baseline"] for r in base]
    out = {"task": task, "metric": M.METRIC_NAME[task], "n": len(ids)}

    if task == "audio":
        import torch
        from transformers import AutoTokenizer, ClapModel, ClapProcessor
        clap = {m.split("/")[-1]: (ClapModel.from_pretrained(m).to("cuda").eval(), ClapProcessor.from_pretrained(m))
                for m in R.LAION}
        pos = [m.text_model.embeddings.position_embeddings.weight.detach().cpu().numpy() for m, _ in clap.values()]
        same = np.all([(p == pos[0]).all(1) for p in pos], 0)   # RoBERTa: token k uses row k + 1
        out["laion_position_rows_identical_in_all_4"] = {"tokens_1_77": int(same[2:79].sum()), "tokens_78_512": int(same[79:514].sum())}

        def cut77(tag, texts):
            m, p = clap[tag]
            v = []
            with torch.no_grad():
                for i in range(0, len(texts), 32):
                    x = p(text=texts[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
                    v.append(torch.nn.functional.normalize(m.get_text_features(**x).pooler_output.float(), dim=-1).cpu().numpy())
            return R.zscore(R.pool_windows(np.concatenate(v), *ret.win[tag], ret.n))
    else:
        from rank_bm25 import BM25Okapi
        from retrieve import build_fields, tok
        bt = BM25Okapi([tok(t) or ["<empty>"] for t in build_fields(ret.ids)["asr_en"]])

    def ev(texts):
        S = ret.score(texts)
        if task == "audio":
            S["fused_no_msclap"] = np.mean([S[s] for s in ret.SOURCES[1:]], 0)
            for t in clap:
                S[f"{t}_cut77"] = cut77(t, texts)
            S["fused_cut77"] = np.mean([S[s] for s in ("msclap2023", "bm25", "dense")] + [S[f"{t}_cut77"] for t in clap], 0)
        else:
            S["bm25_transcript"] = np.stack([bt.get_scores(tok(t)) for t in texts])
        o = {}
        for s, m in S.items():
            top = R.topk(m, ret.ids, 10)
            o[s] = (np.array([M.metric(task, t, lab[q]) for t, q in zip(top, ids)]), top)
        return o

    B = ev(txt)
    out["clean"] = {s: float(v[0].mean()) for s, v in B.items()}
    d = lambda E, s, C=B: E[s][0] - C[s][0]
    ov = lambda E, s, C=B: np.array([M.overlap10(a, b) for a, b in zip(E[s][1], C[s][1])])
    summ = lambda E, C=B: {s: {"score": float(E[s][0].mean()), "delta": stp(d(E, s, C)), "overlap": st(ov(E, s, C))} for s in E}
    pair = lambda E, F: {s: {"delta": stp(d(E, s) - d(F, s)), "overlap": st(ov(E, s) - ov(F, s))} for s in E}

    committed = {(r["query_id"], r["condition"]): r["query"] for r in read(RES / "queries" / "task4" / f"{task}_intensity.jsonl")}
    out["position"] = {}
    for rate in RATES:
        end, front = (variants(task, ids, txt, rate, x) for x in ("end", "front"))
        assert end == [committed[q, str(rate)] for q in ids], "noise text differs from the committed Exp. 4 queries"
        E, F = ev(end), ev(front)
        out["position"][str(rate)] = {"end": summ(E), "front": summ(F), "front_minus_end": pair(F, E)}
        if rate == 200:
            admin = E
            if task == "audio":
                gpt2, rob = AutoTokenizer.from_pretrained("gpt2"), next(iter(clap.values()))[1].tokenizer
                n_all = np.array([len(gpt2.encode(t)) for t in front])
                n_noise = np.array([len(gpt2.encode(noise(task, q, b, 200))) for q, b in zip(ids, txt)])
                out["msclap_front_200"] = {"query_partly_or_fully_cut": int((n_all > 74).sum()), "query_fully_cut": int((n_noise >= 74).sum())}
                out["share_over_77_roberta_tokens_end_200"] = float(np.mean([len(rob.encode(t)) > 77 for t in end]))
                unj = lambda X: float(np.mean([np.mean([c not in lab[q] for c in t]) for t, q in zip(X["fused"][1], ids)]))
                out["unjudged_share_top10"] = {"clean": unj(B), "end_200": unj(E)}

    out["seeds_200"] = {str(s): {x: summ(ev(variants(task, ids, txt, 200, x, seed=s))) for x in ("end", "front")} for s in SEEDS}
    out["pools_end_200"] = {}
    for p in ("facts", "forum"):
        E = ev(variants(task, ids, txt, 200, "end", pool=p))
        out["pools_end_200"][p] = {**summ(E), "minus_admin": pair(E, admin)}
    if task == "audio":
        v1 = read(RES / "queries" / "audio_baseline_v1.jsonl")
        assert [r["query_id"] for r in v1] == ids
        t1 = [r["baseline"] for r in v1]
        out["clean_v1_end_200"] = summ(ev(variants(task, ids, t1, 200, "end")), ev(t1))
    OUT.mkdir(exist_ok=True)
    json.dump(out, open(OUT / f"followup_{task}.json", "w"), indent=1)
    print("wrote", f"followup_{task}.json", flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:] or ["audio", "video"]:
        run(t)
