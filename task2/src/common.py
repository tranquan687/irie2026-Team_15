import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FEAT = os.path.join(ROOT, "features")


def load_ids():
    return [l.strip() for l in open(os.path.join(DATA, "video_ids.txt")) if l.strip()]


def load_queries(split):
    return [json.loads(l) for l in open(os.path.join(DATA, "queries", f"{split}.jsonl"))]


# ---------------- ASR -> text ----------------
_HALLU = re.compile(
    r"^(bye\.?|thank you\.?|thanks for watching!?|you|\.+|subtitles by.*|please subscribe.*)$", re.I
)


def _clean(segs):
    out, prev = [], None
    for s in segs:
        t = s["text"].strip()
        if not t or t == prev or _HALLU.match(t):
            continue
        if s.get("no_speech_prob", 0) > 0.8 and s.get("avg_logprob", 0) < -0.8:
            continue
        out.append(t)
        prev = t
    return " ".join(out)


def asr_text(vid):
    """Returns (english_text, original_text). Empty strings when no reliable speech."""
    p = os.path.join(FEAT, "asr", vid + ".json")
    if not os.path.exists(p):
        return "", ""
    r = json.load(open(p))
    orig = _clean(r.get("segments", []))
    if r.get("language_prob", 1) < 0.5 and len(orig) < 40:  # music / noise hallucination
        return "", ""
    if r.get("language") == "en":
        return orig, orig
    return _clean(r.get("translation", [])), orig


def caption_text(vid, sub="caption"):
    """VLM description with markdown noise and duplicate lines removed."""
    p = os.path.join(FEAT, sub, vid + ".json")
    if not os.path.exists(p):
        return ""
    seen, out = set(), []
    for line in json.load(open(p))["caption"].splitlines():
        line = re.sub(r"[*#]+", "", line).strip(" -\t")
        if line and line.lower() not in seen:
            seen.add(line.lower())
            out.append(line)
    return "\n".join(out)


# ---------------- metrics ----------------
def mrr_at_10(ranked, answer):
    r = ranked[:10]
    return 1.0 / (r.index(answer) + 1) if answer in r else 0.0


def evaluate(rankings, queries, ks=(1, 10, 50, 100)):
    """rankings: dict qid -> list of video ids (best first)."""
    res = {"MRR@10": 0.0}
    res.update({f"R@{k}": 0.0 for k in ks})
    for q in queries:
        rk = rankings[q["query_id"]]
        res["MRR@10"] += mrr_at_10(rk, q["answer"])
        for k in ks:
            res[f"R@{k}"] += q["answer"] in rk[:k]
    return {k: round(v / len(queries), 4) for k, v in res.items()}


def write_submission(rankings, queries, path):
    with open(path, "w") as f:
        f.write("query_id,video_ids\n")
        for q in queries:
            f.write(q["query_id"] + "," + " ".join(rankings[q["query_id"]][:10]) + "\n")
