"""Exp. 3 (noise position) and Exp. 4 (noise intensity): build the query variants.

Input   research/queries/{audio,video}_baseline.jsonl, field `baseline` (never modified)
Output  research/queries/task3/{audio,video}_position.jsonl    condition: prefix | middle | suffix
        research/queries/task4/{audio,video}_intensity.jsonl   condition: 0 | 50 | 100 | 200 (percent)
Fields  query_id, condition, query, distractor, clean_words, added_words, n_sentences

Each query gets its own seeded order of the sentence pool, without the sentences that share a BM25 term
with the query (the retrievers' own tokenizers), so a distractor never repeats a query word. Exp. 3 uses the first sentence.
Exp. 4 appends the first round(rate * n) words of the concatenated order (halves round up, so a
one-word query still gets one word at 50%); smaller amounts are therefore prefixes of larger ones,
and the last sentence may be cut. "Words" are whitespace-separated, as in the study design.
Deterministic: running it again writes identical files.

    python research/exp34/make_variants.py
"""
import ast
import json
import random
import re
from collections import Counter
from pathlib import Path

RES = Path(__file__).resolve().parent.parent
Q = RES / "queries"
SEED = 2026
N_EXPECTED = {"audio": 279, "video": 166}
RATES = [0, 50, 100, 200]

# Everyday admin, first person, exactly six words each, so Exp. 3 distractors have equal length.
POOL = """My assignment is due this Friday.
I need to renew my insurance.
My tax return is almost finished.
I submitted the application last week.
I have an appointment on Tuesday.
My supervisor approved the budget yesterday.
I forgot to update my password.
My subscription expires at month end.
I need to reschedule our meeting.
My refund has not arrived yet.
I should review the contract tomorrow.
My schedule is full until Thursday.
I am waiting for a confirmation.
My deadline was extended until Sunday.
I must fill in another form.
My colleague will send the invoice.
I finally paid the monthly bill.
My membership needs to be renewed.
I asked for a deadline extension.
My report needs one more revision.
I need two signatures by Monday.
My email address has changed recently.
I will compare the prices later.
My request is still under review.
I have to update my resume.
My savings plan starts next month.
I registered for the course early.
My reimbursement was approved this morning.
I missed the registration deadline again.
My weekly summary is nearly ready.
I need to correct my details.
My account settings need an update.
I plan to finish it tonight.
My proposal was accepted on Wednesday.
I owe my roommate some money.
My tuition payment is due soon.""".splitlines()

# Topics the distractors must not touch (whole words).
BANNED = set("""sound sounds noise audio hear heard listen loud quiet music song voice call phone ring bell see saw
look watch video picture image color animal dog cat bird car bus train truck plane vehicle road street house room
office school park city home store shop library bank beach forest door water rain wind clip record play""".split())

ABBREV = {"vs", "mr", "mrs", "ms", "dr", "st", "no", "e.g", "i.e", "etc", "jr", "sr", "ft", "feat"}


def boundaries(text):
    """Character offsets where a new sentence starts. Not after abbreviations or decimals, not inside
    double quotes, and only when the next sentence starts with a capital, a digit or a quote."""
    out = []
    for m in re.finditer(r'[.!?]+["\')\]]*\s+(?=["\'(]?[A-Z0-9])', text):
        before = text[:m.end()]
        if (before.count('"') + before.count("“") + before.count("”")) % 2:
            continue
        word = text[:m.start()].split()[-1].lower().strip("\"'(") if text[:m.start()].split() else ""
        if m.group().startswith(".") and word in ABBREV:
            continue
        out.append(m.end())
    return out


def middle(text):
    """Boundary nearest the middle in words (the earlier one on ties), or None for one sentence."""
    b, n = boundaries(text), len(text.split())
    return min(b, key=lambda p: (abs(len(text[:p].split()) - n / 2), p)) if b else None


def load_tokenizer(task):
    """The BM25 tokenizer of the task's retriever, taken from its source (importing it needs torch)."""
    path, fn = {"audio": ("task1/src/text_scores.py", "tokenize"), "video": ("task2/src/retrieve.py", "tok")}[task]
    tree = ast.parse((RES.parent / path).read_text(encoding="utf-8"))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == fn)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "STOP")]
    ns = {"re": re}
    exec(compile(ast.Module(keep, []), path, "exec"), ns)
    return ns[fn]


def n_added(rate, n):
    return (rate * n + 50) // 100


def load(task):
    return [json.loads(l) for l in open(Q / f"{task}_baseline.jsonl", encoding="utf-8")]


def build(task):
    pos, inten = [], []
    terms = load_tokenizer(task)
    for r in load(task):
        qid, base = r["query_id"], r["baseline"]
        n, k = len(base.split()), len(boundaries(base)) + 1
        order = random.Random(f"{SEED}|{task}|{qid}").sample(POOL, len(POOL))
        own = set(terms(base))
        order = [s for s in order if not own & set(terms(s))]
        common = {"clean_words": n, "n_sentences": k}
        d = order[0]
        variants = {"prefix": f"{d} {base}", "suffix": f"{base} {d}"}
        p = middle(base)
        if p is not None:
            variants["middle"] = f"{base[:p]}{d} {base[p:]}"
        for c in ["prefix", "middle", "suffix"]:
            if c in variants:
                pos.append({"query_id": qid, "condition": c, "query": variants[c], "distractor": d,
                            "added_words": len(d.split()), **common})
        words = " ".join(order).split()
        for rate in RATES:
            t = " ".join(words[:n_added(rate, n)])
            inten.append({"query_id": qid, "condition": str(rate), "query": f"{base} {t}" if t else base,
                          "distractor": t, "added_words": len(t.split()), **common})
    return pos, inten


def check(task, pos, inten):
    base = {r["query_id"]: r["baseline"] for r in load(task)}
    n = N_EXPECTED[task]
    assert len(base) == n
    c3, c4 = Counter(r["condition"] for r in pos), Counter(r["condition"] for r in inten)
    n_mid = sum(middle(b) is not None for b in base.values())
    assert c3 == Counter(prefix=n, suffix=n, middle=n_mid), c3
    assert c4 == Counter({str(x): n for x in RATES}), c4
    terms = load_tokenizer(task)
    for r in pos + inten:
        assert not set(terms(base[r["query_id"]])) & set(terms(r["distractor"])), r["query_id"]
    P, I = {}, {}
    for r in pos:
        P.setdefault(r["query_id"], {})[r["condition"]] = r
    for r in inten:
        I.setdefault(r["query_id"], {})[r["condition"]] = r
    for q, b in base.items():
        nw = len(b.split())
        assert len({r["distractor"] for r in P[q].values()}) == 1
        for c, r in P[q].items():
            d, s = r["distractor"], r["query"]
            assert s.count(d) == 1 and len(s.split()) == nw + r["added_words"]
            assert (s.replace(d + " ", "", 1) if c != "suffix" else s[: -len(d) - 1]) == b, (q, c)
        assert I[q]["0"]["query"] == b and I[q]["0"]["distractor"] == ""
        for rate in RATES:
            r = I[q][str(rate)]
            assert r["added_words"] == n_added(rate, nw) and len(r["query"].split()) == nw + r["added_words"]
            assert r["query"][: len(b)] == b and r["query"][len(b):].strip() == r["distractor"]
        for lo, hi in zip(RATES, RATES[1:]):
            a, z = I[q][str(lo)]["distractor"].split(), I[q][str(hi)]["distractor"].split()
            assert z[: len(a)] == a
            assert I[q][str(hi)]["query"].startswith(I[q][str(lo)]["query"])
    return c3, c4


def main():
    assert len(set(POOL)) == len(POOL)
    for s in POOL:
        assert len(s.split()) == 6, s
        assert not BANNED & set(re.findall(r"[a-z]+", s.lower())), s
    for task in ["audio", "video"]:
        pos, inten = build(task)
        assert (pos, inten) == build(task)
        c3, c4 = check(task, pos, inten)
        for folder, name, rows in [("task3", "position", pos), ("task4", "intensity", inten)]:
            (Q / folder).mkdir(parents=True, exist_ok=True)
            with open(Q / folder / f"{task}_{name}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{task}: checks passed | exp3 {dict(c3)} | exp4 {dict(c4)} | "
              f"one-sentence queries (no middle): {N_EXPECTED[task] - c3['middle']}")


if __name__ == "__main__":
    main()
