"""Fixed text-in retrievers for the robustness study.

Every perturbed query is a plain string, so each benchmark gets one retriever that maps any
query string to a score for every corpus item. Media index, models and fusion weights are those
of the team's Kaggle systems and never change between experiments.

AudioRetriever (Task 1, 2,239 clips) -- the zero-shot first stage of the Task 1 system, applied
to the query string itself (no LLM rewrite, no trained adapter, so nothing absorbs the edit):
    5 CLAP models (MS-CLAP 2023 + 4 LAION checkpoints), max+mean over cached audio windows
    + BM25 and Qwen3-Embedding-4B over Qwen2-Audio clip captions + AST tags
    each source z-scored over the corpus per query, fused by an equal-weight mean (7 sources).

VideoRetriever (Task 2, 3,193 videos) -- the first stage of the Task 2 system:
    z(dense, description) + z(dense, description+transcript) + 0.3 z(BM25, description+transcript)
    with Qwen3-Embedding-4B and the task instruction. The VLM reranker is not used: it costs
    ~16 s per query, too much for thousands of query variants.

Text embeddings are cached per source in research/cache/, keyed by the exact string, so a
variant is embedded only once across all experiments.
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

IRIE = Path(__file__).resolve().parent.parent
CACHE = IRIE / "research" / "cache"
T1, T2 = IRIE / "task1", IRIE / "task2"
MSCLAP_PY = Path.home() / "miniconda3" / "envs" / "msclap" / "bin" / "python"
LAION = ["laion/larger_clap_general", "laion/clap-htsat-unfused", "laion/clap-htsat-fused",
         "laion/larger_clap_music_and_speech"]
EMB = "Qwen/Qwen3-Embedding-4B"


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


class EmbCache:
    """{text: vector} on disk; embed_fn is only called for strings never seen before."""

    def __init__(self, name):
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / f"textemb_{name}.pkl"
        self.d = pickle.load(open(self.path, "rb")) if self.path.exists() else {}

    def get(self, texts, embed_fn):
        new = sorted({t for t in texts if t not in self.d})
        if new:
            for t, v in zip(new, embed_fn(new)):
                self.d[t] = np.asarray(v, dtype=np.float32)
            tmp = self.path.with_suffix(".tmp")
            pickle.dump(self.d, open(tmp, "wb"))
            os.replace(tmp, self.path)
        return np.stack([self.d[t] for t in texts])


def pool_windows(q, win, cidx, n):
    """[Q, D] x [W, D] -> [Q, n] with max+mean pooling over each item's windows/segments."""
    s = q @ win.T
    mx = np.full((len(q), n), -np.inf, np.float32)
    np.maximum.at(mx.T, cidx, s.T)
    sm = np.zeros((len(q), n), np.float32)
    np.add.at(sm.T, cidx, s.T)
    return 0.5 * (mx + sm / np.bincount(cidx, minlength=n))


def max_segments(q, seg, owner, n):
    s = q @ seg.T
    out = np.full((len(q), n), -np.inf, np.float32)
    np.maximum.at(out.T, owner, s.T)
    return out


class _Qwen3Emb:
    _m = None

    @classmethod
    def model(cls):
        if cls._m is None:
            import torch
            from sentence_transformers import SentenceTransformer
            cls._m = SentenceTransformer(EMB, device="cuda", model_kwargs={"dtype": torch.float16})
        return cls._m


# ====================================================================== Task 1
class AudioRetriever:
    SOURCES = ["msclap2023"] + [m.split("/")[-1] for m in LAION] + ["bm25", "dense"]
    DENSE_INSTR = "Given a request for a sound effect, retrieve descriptions of audio clips that match the requested sound"

    def __init__(self):
        sys.path.insert(0, str(T1 / "src"))
        import csv
        self.sids = [r["sound_id"] for r in csv.DictReader(open(T1 / "irie2026-rwsbench" / "corpus.csv"))]
        self.n = len(self.sids)
        self.win = {}
        for tag in self.SOURCES[:5]:
            z = np.load(T1 / "cache" / tag / "audio_windows.npz")
            assert list(z["sound_ids"]) == self.sids, tag
            self.win[tag] = (z["emb"].astype(np.float32), z["clip_idx"])
        z = np.load(T1 / "cache" / "dense_Qwen3-Embedding-4B" / "doc_segments.npz")
        self.seg, self.seg_owner = z["emb"].astype(np.float32), z["clip_idx"]
        self._bm25 = None
        self.cache = {s: EmbCache(f"audio_{s}") for s in self.SOURCES if s != "bm25"}
        self._clap = {}

    # -- encoders
    def _laion_fn(self, name):
        def fn(texts):
            import torch
            from transformers import ClapModel, ClapProcessor
            from baseline_clap import embed_text
            if name not in self._clap:
                self._clap[name] = (ClapModel.from_pretrained(name).to("cuda").eval(), ClapProcessor.from_pretrained(name))
            m, p = self._clap[name]
            return embed_text(m, p, texts, "cuda")
        return fn

    @staticmethod
    def _msclap_fn(texts):
        with tempfile.TemporaryDirectory() as d:
            json.dump(texts, open(f"{d}/in.json", "w"))
            subprocess.run([str(MSCLAP_PY), str(IRIE / "research" / "msclap_embed.py"), f"{d}/in.json", f"{d}/out.npy"],
                           check=True, stdout=subprocess.DEVNULL)
            return np.load(f"{d}/out.npy")

    def _dense_fn(self, texts):
        return _Qwen3Emb.model().encode(texts, batch_size=16, normalize_embeddings=True,
                                        prompt=f"Instruct: {self.DENSE_INSTR}\nQuery: ")

    def bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            from text_scores import clip_docs, tokenize
            docs, _, _ = clip_docs(self.sids, T1 / "cache" / "captions_Qwen2-Audio-7B-Instruct.jsonl")
            self._bm25, self._tok = BM25Okapi([tokenize(" ".join(d)) for d in docs]), tokenize
        return self._bm25

    # -- scoring
    def score(self, texts):
        """-> {"fused": [N, n_clips], <source>: z-scored [N, n_clips]}"""
        S = {}
        for tag in self.SOURCES[:5]:
            fn = self._msclap_fn if tag == "msclap2023" else self._laion_fn(f"laion/{tag}")
            q = self.cache[tag].get(texts, fn)
            S[tag] = zscore(pool_windows(q, *self.win[tag], self.n))
        bm = self.bm25()
        S["bm25"] = zscore(np.stack([bm.get_scores(self._tok(t)) for t in texts]).astype(np.float32))
        q = self.cache["dense"].get(texts, self._dense_fn)
        S["dense"] = zscore(max_segments(q, self.seg, self.seg_owner, self.n))
        S["fused"] = np.mean([S[s] for s in self.SOURCES], 0)
        return S

    @property
    def ids(self):
        return self.sids


# ====================================================================== Task 2
class VideoRetriever:
    TASK = "Given a description of a short video someone remembers, retrieve the description of that video"

    def __init__(self):
        sys.path.insert(0, str(T2 / "src"))
        from common import load_ids
        from retrieve import build_fields, tok
        self.vids = load_ids()
        fields = build_fields(self.vids)
        self.D = {f: np.load(T2 / "features" / "emb" / f"{f}_Qwen3-Embedding-4B.npy").astype(np.float32)
                  for f in ["full", "caption"]}
        self.has = {f: np.array([bool(t) for t in fields[f]]) for f in self.D}
        from rank_bm25 import BM25Okapi
        self._tok = tok
        self.bm = BM25Okapi([tok(t) or ["<empty>"] for t in fields["full"]])
        self.cache = EmbCache("video_dense")

    def _dense_fn(self, texts):
        return _Qwen3Emb.model().encode(texts, batch_size=16, normalize_embeddings=True,
                                        prompt=f"Instruct: {self.TASK}\nQuery: ")

    def score(self, texts):
        Q = self.cache.get(texts, self._dense_fn)
        S = {}
        for f, D in self.D.items():
            s = Q @ D.T
            s[:, ~self.has[f]] = s[:, self.has[f]].min()
            S[f] = zscore(s)
        S["bm25"] = zscore(np.stack([self.bm.get_scores(self._tok(t)) for t in texts]))
        S["fused"] = S["full"] + S["caption"] + 0.3 * S["bm25"]
        return S

    @property
    def ids(self):
        return self.vids


def get(task):
    return AudioRetriever() if task == "audio" else VideoRetriever()


def topk(M, ids, k=100):
    return [[ids[j] for j in np.argsort(-row)[:k]] for row in M]


