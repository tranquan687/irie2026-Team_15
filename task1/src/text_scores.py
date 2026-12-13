"""Audio->text branch: match queries against text generated from the clips.

Clip side (from the cache):
    captions   cache/captions_<captioner>.jsonl  (one or more segment captions per clip)
    tags       cache/audioset_tags_ast.npz       (AST AudioSet probabilities per clip)
Query side: raw title+query, and the LLM rewrite (captions + tags).

Writes score files in the same format as the CLAP models (z-scored "raw" and "combo"
[Q, n_clips] matrices, train+test queries), so src/ensemble.py can use them:
    cache/bm25/scores_<rw>.npz         BM25 over caption + tag text
    cache/dense_<emb>/scores_<rw>.npz  embedding similarity, max over the clip's segments
    cache/astlabels/scores_<rw>.npz    query -> AudioSet label similarity x clip tag probs

    python src/text_scores.py --which bm25 dense astlabels
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import evaluate as E
from baseline_clap import load_queries, query_text, rank
from cache_scores import DEFAULT_RW, load_rewrites
from retrieve_rewrites import zscore

ROOT = Path(__file__).resolve().parent.parent
TAG_MIN_PROB, TAG_TOP = 0.1, 10
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being
this that these those it its i me my we you your he she they them his her their our us do does did
can could would should will shall may might must have has had not no so than too very just also any
some such into out up down over under again then once here there when where why how all each both
few more most other own same only s t don now need looking look want find anyone sound sounds
please thanks thank hi hello help like something someone get got know make one""".split())


def tokenize(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        for suf in ("ing", "es", "s", "ed"):  # crude stemming, enough for BM25 on short docs
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                t = t[: -len(suf)]
                break
        out.append(t)
    return out


def clip_docs(sids, captions_path):
    """-> per-clip list of segment texts (caption + top AudioSet tags).
    captions_path: one captions file or a list of them (their segments are pooled)."""
    z = np.load(ROOT / "cache" / "audioset_tags_ast.npz")
    labels, pmax = list(z["labels"]), z["prob_max"]
    assert list(z["sound_ids"]) == sids
    tags = []
    for i in range(len(sids)):
        top = [labels[j] for j in np.argsort(-pmax[i])[:TAG_TOP] if pmax[i, j] >= TAG_MIN_PROB]
        tags.append(", ".join(top or [labels[int(np.argmax(pmax[i]))]]))
    caps = defaultdict(list)
    paths = [captions_path] if isinstance(captions_path, (str, Path)) else list(captions_path or [])
    for k, path in enumerate(paths):
        if path and Path(path).exists():
            for o in map(json.loads, open(path)):
                caps[o["sound_id"]].append(((k, o["seg"]), o["caption"]))
    docs = []
    for sid, t in zip(sids, tags):
        segs = [c for _, c in sorted(caps[sid])]
        docs.append([f"{c} Sound tags: {t}." for c in segs] or [f"Sound tags: {t}."])
    return docs, labels, pmax


def query_sides(queries, rw):
    raw = [query_text(q, "title+query") for q in queries]
    rew = []
    for q in queries:
        o = rw[q["query_id"]]
        rew.append(" ".join(o["captions"] or [q["title"]]) + " Sound tags: " + ", ".join(o["tags"]) + ".")
    return raw, rew


def save(tag, rw_path, qids, sids, raw, combo):
    out = ROOT / "cache" / tag / f"scores_{Path(rw_path).stem.replace('rewrites_', '')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, qids=np.array(qids), sound_ids=np.array(sids),
             raw=zscore(raw).astype(np.float32), combo=zscore(combo).astype(np.float32))
    print("saved", out, flush=True)
    return out


def bm25_scores(docs, raw_q, rew_q):
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([tokenize(" ".join(d)) for d in docs])
    f = lambda qs: np.stack([bm.get_scores(tokenize(q)) for q in qs]).astype(np.float32)
    return f(raw_q), f(rew_q)


def dense_scores(docs, raw_q, rew_q, model_name):
    import torch
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_name, device="cuda", model_kwargs={"dtype": torch.float16})
    m.max_seq_length = 512
    flat = [s for d in docs for s in d]
    owner = np.repeat(np.arange(len(docs)), [len(d) for d in docs])
    D = m.encode(flat, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    instr = "Given a request for a sound effect, retrieve descriptions of audio clips that match the requested sound"
    enc = lambda qs: m.encode(qs, batch_size=16, normalize_embeddings=True, show_progress_bar=False,
                              prompt=f"Instruct: {instr}\nQuery: ")

    def per_clip(Q):
        s = Q @ D.T  # [Q, n_segments]
        out = np.full((len(Q), len(docs)), -np.inf, np.float32)
        np.maximum.at(out.T, owner, s.T)
        return out

    return per_clip(enc(raw_q)), per_clip(enc(rew_q)), m


def astlabel_scores(labels, pmax, raw_q, rew_q, model, k=10, temp=0.05):
    """Map each query onto the AudioSet label space (softmax over its top-k most similar
    labels), then score clips by the dot product with their tag probabilities."""
    L = model.encode([f"The sound of {l.lower()}" for l in labels], normalize_embeddings=True)
    instr = "Given a request for a sound effect, retrieve the sound event category that is requested"
    P = pmax / (pmax.sum(1, keepdims=True) + 1e-9)  # per-clip tag distribution

    def f(qs):
        Q = model.encode(qs, batch_size=16, normalize_embeddings=True, prompt=f"Instruct: {instr}\nQuery: ")
        s = Q @ L.T
        w = np.zeros_like(s)
        top = np.argsort(-s, 1)[:, :k]
        for i, t in enumerate(top):
            e = np.exp((s[i, t] - s[i, t].max()) / temp)
            w[i, t] = e / e.sum()
        return (w @ P.T).astype(np.float32)

    return f(raw_q), f(rew_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["bm25", "dense", "astlabels"])
    ap.add_argument("--captions", nargs="+", default=[str(ROOT / "cache" / "captions_Qwen2-Audio-7B-Instruct.jsonl")])
    ap.add_argument("--suffix", default="", help="appended to the source names (e.g. _af3)")
    ap.add_argument("--rewrites", default=str(DEFAULT_RW))
    ap.add_argument("--emb", default="Qwen/Qwen3-Embedding-4B")
    a = ap.parse_args()

    import csv
    sids = [r["sound_id"] for r in csv.DictReader(open(E.DATA / "corpus.csv"))]
    docs, labels, pmax = clip_docs(sids, a.captions)
    n_cap = sum(len(d) for d in docs)
    print(f"{len(docs)} clips, {n_cap} segment docs; example: {docs[0][0][:200]}")

    rw = load_rewrites(a.rewrites)
    qs = load_queries("train") + load_queries("test")
    qids = [q["query_id"] for q in qs]
    raw_q, rew_q = query_sides(qs, rw)
    qrels = E.load_qrels()
    tr = [i for i, q in enumerate(qids) if q in qrels]

    def report(name, raw, combo):
        r = E.evaluate(rank(raw[tr], sids, [qids[i] for i in tr]), qrels)[0]
        c = E.evaluate(rank(combo[tr], sids, [qids[i] for i in tr]), qrels)[0]
        print(f"{name:28s} raw {r:.4f}  combo {c:.4f}", flush=True)

    model = None
    if "bm25" in a.which:
        raw, combo = bm25_scores(docs, raw_q, rew_q)
        report("bm25", raw, combo)
        save("bm25" + a.suffix, a.rewrites, qids, sids, raw, combo)
    if "dense" in a.which:
        raw, combo, model = dense_scores(docs, raw_q, rew_q, a.emb)
        report(f"dense {a.emb}", raw, combo)
        save("dense_" + a.emb.split("/")[-1] + a.suffix, a.rewrites, qids, sids, raw, combo)
    if "astlabels" in a.which:
        if model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(a.emb, device="cuda", model_kwargs={"dtype": torch.float16})
        raw, combo = astlabel_scores(labels, pmax, raw_q, rew_q, model)
        report("astlabels", raw, combo)
        save("astlabels" + a.suffix, a.rewrites, qids, sids, raw, combo)


if __name__ == "__main__":
    main()
