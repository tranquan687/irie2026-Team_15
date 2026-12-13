"""Wall-clock cost of every stage of the final pipeline (for the report's efficiency analysis).

Corpus-side stages are timed on a random sample of clips / segments and extrapolated to the
full corpus by its number of windows / segments; query-side stages are timed on the test
queries. Model loading is excluded and reported separately. One RTX 4090 (24 GB).

    python src/benchmark_efficiency.py [--clips 60] [--out results/efficiency.json]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "irie2026-rwsbench"
CLAPS_HF = ["larger_clap_general", "clap-htsat-unfused", "clap-htsat-fused", "larger_clap_music_and_speech"]


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def gpu_peak():
    v = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.cuda.reset_peak_memory_stats()
    return round(v, 2)


def free(*objs):
    for o in objs:
        del o
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def clap_audio(sample, out):
    """CLAP window embeddings (src/embed_audio_clap.py), per HF model."""
    from transformers import ClapModel, ClapProcessor
    from embed_audio_clap import Clips, SR
    from torch.utils.data import DataLoader
    n_win_full = len(np.load(ROOT / "cache" / "larger_clap_general" / "audio_windows.npz")["clip_idx"])
    for tag in CLAPS_HF:
        t0 = tick()
        model = ClapModel.from_pretrained(f"laion/{tag}").cuda().eval()
        proc = ClapProcessor.from_pretrained(f"laion/{tag}")
        load = tick() - t0
        loader = DataLoader(Clips(sample), batch_size=None, num_workers=8, prefetch_factor=4)
        t0, nw = tick(), 0
        for _, windows in loader:
            for b in range(0, len(windows), 32):
                chunk = [np.asarray(x, dtype=np.float32) for x in windows[b:b + 32]]
                f = {k: v.cuda() for k, v in proc(audio=chunk, sampling_rate=SR, return_tensors="pt").items()}
                with torch.no_grad():
                    model.get_audio_features(**f)
            nw += len(windows)
        dt = tick() - t0
        out[f"audio_emb/{tag}"] = dict(load_s=load, per_window_ms=1000 * dt / nw, sample_windows=nw,
                                      full_corpus_min=dt / nw * n_win_full / 60, peak_gb=gpu_peak())
        print(tag, out[f"audio_emb/{tag}"], flush=True)
        free(model)


def ast_tags(sample, out):
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    from tag_audioset import Clips, MODEL, SR
    from torch.utils.data import DataLoader
    t0 = tick()
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    model = ASTForAudioClassification.from_pretrained(MODEL).cuda().eval()
    load = tick() - t0
    loader = DataLoader(Clips(sample), batch_size=None, num_workers=8, prefetch_factor=4)
    t0, nw = tick(), 0
    for item in loader:
        windows = item[-1] if isinstance(item, (list, tuple)) else item
        for b in range(0, len(windows), 32):
            chunk = [np.asarray(x, dtype=np.float32) for x in windows[b:b + 32]]
            f = fe(chunk, sampling_rate=SR, return_tensors="pt")
            with torch.no_grad():
                model(**{k: v.cuda() for k, v in f.items()}).logits.sigmoid()
        nw += len(windows)
    dt = tick() - t0
    n_full = len(np.load(ROOT / "cache" / "larger_clap_general" / "audio_windows.npz")["clip_idx"])
    out["audio_tags/AST"] = dict(load_s=load, per_window_ms=1000 * dt / nw, sample_windows=nw,
                                 full_corpus_min=dt / nw * n_full / 60, peak_gb=gpu_peak())
    print(out["audio_tags/AST"], flush=True)
    free(model)


def captions(n_seg, out):
    """Qwen2-Audio-7B captions (src/caption_audio.py), batch 8, max 80 new tokens."""
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    from caption_audio import PROMPT, SR, Segments, plan
    from torch.utils.data import DataLoader
    dur = {r["sound_id"]: float(r["duration_s"]) for r in csv.DictReader(open(DATA / "corpus.csv"))}
    items = plan(dur)
    n_full = len(items)
    items = [items[i] for i in np.random.default_rng(0).choice(len(items), n_seg, replace=False)]
    name = "Qwen/Qwen2-Audio-7B-Instruct"
    t0 = tick()
    proc = AutoProcessor.from_pretrained(name)
    proc.tokenizer.padding_side = "left"
    model = Qwen2AudioForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
    load = tick() - t0
    conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    loader = DataLoader(Segments(items), batch_size=8, num_workers=8, collate_fn=lambda b: list(zip(*b)))
    t0 = tick()
    for _, _, _, audios in loader:
        audios = [y if len(y) >= SR // 2 else np.pad(y, (0, SR // 2 - len(y))) for y in audios]
        enc = proc(text=[text] * len(audios), audio=list(audios), sampling_rate=SR, return_tensors="pt",
                   padding=True).to("cuda")
        enc["input_features"] = enc["input_features"].to(torch.bfloat16)
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=80, do_sample=False)
    dt = tick() - t0
    out["captions/Qwen2-Audio-7B"] = dict(load_s=load, per_segment_ms=1000 * dt / n_seg, sample_segments=n_seg,
                                          full_corpus_min=dt / n_seg * n_full / 60, full_segments=n_full,
                                          peak_gb=gpu_peak())
    print(out["captions/Qwen2-Audio-7B"], flush=True)
    free(model)


def rewrite(n_q, out, variant="base"):
    """Qwen3-8B query rewriting (src/rewrite_queries.py): batch 24, max 400 new tokens (1500 thinking).
    variant: base (greedy) | sample3 (3 sampled sequences) | fewshot (4 real examples) | think"""
    import rewrite_queries as R
    from transformers import AutoModelForCausalLM, AutoTokenizer
    qs = [json.loads(l) for l in open(DATA / "test" / "queries.jsonl")][:n_q]
    qs.sort(key=lambda q: len(q["query"]))
    t0 = tick()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    load = tick() - t0

    shots = R.fewshot_examples() if variant == "fewshot" else [(R.EXAMPLE_USER, R.EXAMPLE_ASSISTANT)]
    gen_kw = dict(max_new_tokens=1500 if variant == "think" else 400)
    bs = 24
    if variant == "sample3":
        gen_kw.update(do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=3)
        bs = 4
    if variant == "fewshot":
        bs = 6

    def prompt(q):
        msgs = [{"role": "system", "content": R.SYSTEM + (R.FEWSHOT_NOTE if variant == "fewshot" else "")}]
        for u, r in shots:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
        msgs.append({"role": "user", "content": R.user_msg(q)})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=variant == "think")

    t0, ntok = tick(), 0
    for i in range(0, len(qs), bs):
        enc = tok([prompt(q) for q in qs[i:i + bs]], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, **gen_kw)
        ntok += int((g[:, enc["input_ids"].shape[1]:] != tok.pad_token_id).sum())
    dt = tick() - t0
    out[f"query/rewrite_Qwen3-8B_{variant}"] = dict(load_s=load, per_query_ms=1000 * dt / n_q, sample_queries=n_q,
                                         gen_tokens_per_query=ntok / n_q, all_200_test_min=dt / n_q * 200 / 60,
                                         peak_gb=gpu_peak())
    print(out[f"query/rewrite_Qwen3-8B_{variant}"], flush=True)
    free(model)


def query_side(out):
    """Text encoders over the 200 test queries (raw + rewritten captions/tags) and scoring."""
    from transformers import ClapModel, ClapProcessor
    from baseline_clap import embed_text, load_queries, query_text
    from cache_scores import load_rewrites
    rw = load_rewrites()
    qs = load_queries("test")
    caps = [rw[q["query_id"]]["captions"] or [q["title"]] for q in qs]
    texts = ([query_text(q, "title+query") for q in qs]
             + [". ".join(c) + ". " + ", ".join(rw[q["query_id"]]["tags"]) for q, c in zip(qs, caps)]
             + [", ".join(rw[q["query_id"]]["tags"]) or q["title"] for q in qs] + [c for cs in caps for c in cs])
    tot = 0.0
    for tag in CLAPS_HF:
        model = ClapModel.from_pretrained(f"laion/{tag}").cuda().eval()
        proc = ClapProcessor.from_pretrained(f"laion/{tag}")
        t0 = tick()
        embed_text(model, proc, texts, "cuda")
        tot += tick() - t0
        free(model)
    out["query/clap_text_4models"] = dict(texts=len(texts), total_s=tot, per_query_ms=1000 * tot / 200)
    print(out["query/clap_text_4models"], flush=True)

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("Qwen/Qwen3-Embedding-4B", device="cuda", model_kwargs={"dtype": torch.float16})
    m.max_seq_length = 512
    docs = [json.loads(l)["caption"] for l in open(ROOT / "cache" / "captions_Qwen2-Audio-7B-Instruct.jsonl")]
    t0 = tick()
    m.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    t_doc = tick() - t0
    raw = [query_text(q, "title+query") for q in qs]
    rew = [". ".join(c) + ". " + ", ".join(rw[q["query_id"]]["tags"]) for q, c in zip(qs, caps)]
    t0 = tick()
    m.encode(raw + rew, batch_size=16, normalize_embeddings=True, show_progress_bar=False, prompt="Query: ")
    t_q = tick() - t0
    out["corpus/dense_doc_Qwen3-Embedding-4B"] = dict(segments=len(docs), total_min=t_doc / 60, peak_gb=gpu_peak())
    out["query/dense_Qwen3-Embedding-4B"] = dict(total_s=t_q, per_query_ms=1000 * t_q / 200)
    print(out["query/dense_Qwen3-Embedding-4B"], out["corpus/dense_doc_Qwen3-Embedding-4B"], flush=True)
    free(m)

    from text_scores import tokenize
    from rank_bm25 import BM25Okapi
    t0 = time.perf_counter()
    bm = BM25Okapi([tokenize(d) for d in docs])
    for q in raw + rew:
        bm.get_scores(tokenize(q))
    out["query/bm25"] = dict(total_s=time.perf_counter() - t0)

    # pooled CLAP scoring of the 200 test queries against all windows (4 reps x 5 models, GPU)
    import adapter as A
    t0 = tick()
    n = 0
    for tag in A.CLAPS:
        sc = A.Scorer(tag, "cuda")
        z = np.load(ROOT / "cache" / tag / "qemb_Qwen3-8B.npz")
        te = [i for i, q in enumerate(z["qids"]) if q.startswith("test_")]
        W = torch.zeros(sc.win.shape[1], sc.win.shape[1], device="cuda")
        for r in A.REPS:
            with torch.no_grad():
                sc(A.adapt(W, torch.tensor(z[r][te], device="cuda"))).cpu()
            n += 1
    out["query/clap_scoring_pooling_adapter"] = dict(matrices=n, total_s=tick() - t0)
    print(out["query/clap_scoring_pooling_adapter"], flush=True)

    from first_stage_recall import get_first_stage
    t0 = time.perf_counter()
    qids, sids, s = get_first_stage("adapt2")
    np.argsort(-s, 1)[:, :10]
    out["query/fusion_and_ranking_all_479q"] = dict(total_s=time.perf_counter() - t0)


def adapter_training(out):
    import adapter as A
    import evaluate as E
    tag = "msclap2023"
    sc = A.Scorer(tag, "cuda")
    views = ["Qwen3-8B", "Qwen3-8B-sample3", "Qwen3-8B-fewshot", "Qwen3-8B-think"]
    Z = [np.load(ROOT / "cache" / tag / f"qemb_{v}.npz") for v in views]
    qids = list(Z[0]["qids"])
    qrels = E.load_qrels()
    tr = [i for i, q in enumerate(qids) if q in qrels]
    reps = [(0, "raw")] + [(k, r) for k in range(4) for r in A.REPS if r != "raw"]
    Q = torch.stack([torch.tensor(Z[k][r][tr], device="cuda") for k, r in reps])
    sid_ix = {d: j for j, d in enumerate(sc.sids)}
    Y = torch.zeros(len(tr), sc.n, device="cuda")
    for a, i in enumerate(tr):
        for d, v in qrels[qids[i]].items():
            Y[a, sid_ix[d]] = float(v)
    t0 = tick()
    A.train(sc, Q, Y, steps=100, l2=0.1, lr=1e-3)
    dt = tick() - t0
    # per model: 5 folds + all-train fit, 5 seeds each
    out["train/adapter_one_fit"] = dict(model=tag, seconds=dt, params=int(sc.win.shape[1] ** 2),
                                        full_adapt2_5models_min=dt * 6 * 5 * 5 / 60, peak_gb=gpu_peak())
    print(out["train/adapter_one_fit"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=60)
    ap.add_argument("--segments", type=int, default=48)
    ap.add_argument("--queries", type=int, default=48)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "results" / "efficiency.json"))
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = json.load(open(out_path)) if out_path.exists() else {}
    sids = [r["sound_id"] for r in csv.DictReader(open(DATA / "corpus.csv"))]
    sample = [sids[i] for i in np.random.default_rng(0).choice(len(sids), a.clips, replace=False)]
    steps = {"clap": lambda: clap_audio(sample, out), "ast": lambda: ast_tags(sample, out),
             "captions": lambda: captions(a.segments, out), "rewrite": lambda: rewrite(a.queries, out),
             **{f"rewrite_{v}": (lambda v=v: rewrite(a.queries, out, v)) for v in ("sample3", "fewshot", "think")},
             "query": lambda: query_side(out), "adapter": lambda: adapter_training(out)}
    for name, f in steps.items():
        if a.only and name not in a.only:
            continue
        f()
        json.dump(out, open(out_path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
