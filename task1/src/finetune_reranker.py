"""Fine-tune Qwen3-Reranker (LoRA) on the train qrels and rerank the first stage's top-K.

Pairs: (query text, clip text) as in src/rerank_text.py (title + request + rewrite captions;
Qwen2-Audio captions + AST tags). Score = logit("yes") - logit("no") at the last position.
The body is truncated before the fixed suffix is appended, so the answer prompt is never cut.

Training (per fold): each step takes one train query and a group of its candidates: every
relevant clip plus negatives drawn from its judged-0 clips and its unjudged top-K candidates
(unjudged count as 0 in the metric too). Loss: listwise softmax cross-entropy against the
target distribution proportional to relevance (2/1).

Out-of-fold: 5 folds by query; a held-out query's top-K pairs are scored by the model trained
on the other folds. Test queries: a model trained on all train queries.
Scores go to cache/rerank_ft_<model>[_tag].jsonl ({"qid", "sid", "score"}); then the usual
fusion inside the top-K (src/rerank_audiollm.fuse), lam by nested CV.

    python src/finetune_reranker.py --train [--model Qwen/Qwen3-Reranker-0.6B --epochs 2]
    python src/finetune_reranker.py --zeroshot          # same scoring without training (control)
    python src/finetune_reranker.py                     # fuse + evaluate + write runs
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

import evaluate as E
import rerank_audiollm as RA
from baseline_clap import load_queries
from cache_scores import load_rewrites
from first_stage_recall import KINDS, get_first_stage, nested_cv
from rerank_text import INSTRUCT, SYSTEM, doc_texts, query_text

ROOT = Path(__file__).resolve().parent.parent
PREFIX = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def cache_path(model, tag):
    return ROOT / "cache" / f"rerank_ft_{model.split('/')[-1]}{tag}.jsonl"


class Pairs:
    """Tokenisation of (query, clip) pairs with the answer suffix always kept."""

    def __init__(self, tok, qtext, dtext, max_len):
        self.tok, self.qtext, self.dtext, self.max_len = tok, qtext, dtext, max_len
        self.pre = tok.encode(PREFIX, add_special_tokens=False)
        self.suf = tok.encode(SUFFIX, add_special_tokens=False)

    def batch(self, pairs, dev):
        import torch
        seqs = []
        room = self.max_len - len(self.pre) - len(self.suf)
        for q, sid in pairs:
            body = f"<Instruct>: {INSTRUCT}\n<Query>: {self.qtext[q]}\n<Document>: {self.dtext[sid]}"
            ids = self.tok.encode(body, add_special_tokens=False)
            if len(ids) > room:  # keep the document: cut the query side (its middle) first
                d = self.tok.encode(f"\n<Document>: {self.dtext[sid]}", add_special_tokens=False)[: room // 2]
                ids = self.tok.encode(body.split("\n<Document>: ")[0], add_special_tokens=False)[: room - len(d)] + d
            seqs.append(self.pre + ids + self.suf)
        L = max(map(len, seqs))
        pad = self.tok.pad_token_id
        input_ids = torch.tensor([[pad] * (L - len(x)) + x for x in seqs], device=dev)  # left padding
        attn = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in seqs], device=dev)
        return input_ids, attn


def load_model(name, lora, dev):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=dev)
    if lora:
        from peft import LoraConfig, get_peft_model
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
    return tok, model


def pair_logits(model, tok, input_ids, attn):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state[:, -1]
    lg = base.lm_head(h).float()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    return lg[:, yes] - lg[:, no]


def train_fold(model, tok, P, groups, epochs, lr, group_size, seed):
    import torch
    rnd = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    steps = epochs * len(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    model.train()
    order = [g for _ in range(epochs) for g in rnd.sample(groups, len(groups))]
    for step, (q, pos, neg) in enumerate(order):
        p = pos[: group_size // 2]
        n = rnd.sample(neg, min(len(neg), group_size - len(p)))
        pairs = [(q, d) for d, _ in p] + [(q, d) for d in n]
        y = torch.tensor([r for _, r in p] + [0.0] * len(n), device="cuda")
        s = pair_logits(model, tok, *P.batch(pairs, "cuda"))
        loss = -(y / y.sum() * torch.log_softmax(s, 0)).sum()
        loss.backward()
        opt.step(); sched.step(); opt.zero_grad()
        if step % 100 == 0:
            print(f"    step {step}/{steps} loss {loss.item():.3f}", flush=True)
    model.eval()


def score(model, tok, P, pairs, batch=16):
    import torch
    out = []
    with torch.no_grad():
        for b in range(0, len(pairs), batch):
            out += pair_logits(model, tok, *P.batch(pairs[b:b + batch], "cuda")).cpu().tolist()
    return out


def run(a):
    import torch
    rw = load_rewrites()
    qs = {q["query_id"]: q for q in load_queries("train") + load_queries("test")}
    qids, sids, s = get_first_stage(a.first)
    cand = {q: [sids[j] for j in np.argsort(-s[i])[:a.k]] for i, q in enumerate(qids)}
    qtext = {q: query_text(qs[q], rw) for q in qids}
    dtext = dict(zip(sids, doc_texts(sids)))
    qrels = E.load_qrels()
    trq = [q for q in qids if q in qrels]
    teq = [q for q in qids if q.startswith("test_")]
    fold = dict(zip(trq, np.random.default_rng(0).permutation(len(trq)) % a.folds))

    def groups(qs_):
        g = []
        for q in qs_:
            pos = sorted([(d, float(r)) for d, r in qrels[q].items() if r > 0], key=lambda x: -x[1])
            neg = [d for d, r in qrels[q].items() if r == 0] + [d for d in cand[q] if d not in qrels[q]]
            if pos and neg:
                g.append((q, pos, neg))
        return g

    out = cache_path(a.model, a.tag)
    done = {o["qid"] for o in map(json.loads, open(out))} if out.exists() else set()
    plan = [(k, [q for q in trq if fold[q] == k]) for k in range(a.folds)] + [("all", teq)]
    for k, held in plan:
        held = [q for q in held if q not in done]
        if not held:
            continue
        torch.manual_seed(a.seed)
        tok, model = load_model(a.model, lora=not a.zeroshot, dev="cuda")
        P = Pairs(tok, qtext, dtext, a.max_len)
        if not a.zeroshot:
            fit = [q for q in trq if fold[q] != k] if k != "all" else trq
            print(f"fold {k}: training on {len(fit)} queries", flush=True)
            train_fold(model, tok, P, groups(fit), a.epochs, a.lr, a.group, a.seed)
        pairs = [(q, d) for q in held for d in cand[q]]
        sc = score(model, tok, P, pairs)
        with open(out, "a") as f:
            for (q, d), v in zip(pairs, sc):
                f.write(json.dumps({"qid": q, "sid": d, "score": v, "fold": str(k)}) + "\n")
        print(f"fold {k}: scored {len(pairs)} pairs", flush=True)
        del model
        torch.cuda.empty_cache()


def fuse_eval(a):
    llm = {(o["qid"], o["sid"]): o["score"] for o in map(json.loads, open(cache_path(a.model, a.tag)))}
    RA.K = a.k
    qids, sids, s = get_first_stage(a.first)
    qrels = E.load_qrels()
    tr = [i for i, q in enumerate(qids) if q in qrels]
    trq = [qids[i] for i in tr]
    grid = np.round(np.linspace(0, 1, 21), 2)
    per = {l: E.evaluate(RA.fuse(trq, sids, s[tr], llm, l), qrels, trq)[1] for l in grid}
    print("  ".join(f"{l:.1f}:{np.mean(list(per[l].values())):.4f}" for l in grid[::2]))
    oof, best, chosen = nested_cv(per, trq)
    print(f"first stage {np.mean(list(per[0.0].values())):.4f}  reranker alone {np.mean(list(per[1.0].values())):.4f}  "
          f"fused OOF {oof:.4f}  (lam folds {[float(c) for c in chosen]}; all {best})")
    d = np.array([per[best][q] - per[0.0][q] for q in trq])
    bs = np.sort([np.random.default_rng(i).choice(d, len(d)).mean() for i in range(3000)])
    print(f"fused vs first stage (in-sample lam): {d.mean():+.4f}  95% CI [{bs[75]:+.4f}, {bs[2925]:+.4f}]  "
          f"better {(d > 1e-9).sum()} / worse {(d < -1e-9).sum()}")
    te = [i for i, q in enumerate(qids) if q.startswith("test_")]
    if all((qids[i], sids[j]) in llm for i in te for j in np.argsort(-s[i])[:a.k]):
        name = f"rerank_ft_{a.model.split('/')[-1]}{a.tag}"
        for split, idx in [("train", tr), ("test", te)]:
            E.write_run(RA.fuse([qids[i] for i in idx], sids, s[idx], llm, best), ROOT / "runs" / f"{name}_{split}.csv")
        print(f"wrote runs/{name}_{{train,test}}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    ap.add_argument("--train", action="store_true", help="fine-tune per fold and score")
    ap.add_argument("--zeroshot", action="store_true", help="score without fine-tuning (control)")
    ap.add_argument("--first", default="adapt2", choices=KINDS)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix of the cache / run names")
    a = ap.parse_args()
    if a.zeroshot and not a.tag:
        a.tag = "_zeroshot"
    if a.train or a.zeroshot:
        run(a)
    fuse_eval(a)


if __name__ == "__main__":
    main()
