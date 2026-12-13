"""MS-CLAP 2023 text embeddings for arbitrary strings (run in the `msclap` conda env).

    ~/miniconda3/envs/msclap/bin/python research/msclap_embed.py IN.json OUT.npy

IN.json is a JSON list of strings. Text longer than the 77-token limit is cut exactly as in
task1/src/msclap_scores.py (the GPT-2 end-of-text token is kept).
"""
import json
import sys

import numpy as np
import torch
from msclap import CLAP


def main():
    texts = json.load(open(sys.argv[1]))
    clap = CLAP(version="2023", use_cuda=torch.cuda.is_available())
    clap.clap.eval()
    tok, limit = clap.tokenizer, clap.args.text_len - 3

    def fit(t):
        ids = tok.encode(t)
        return t if len(ids) <= limit else tok.decode(ids[:limit])

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            e = clap.get_text_embeddings([fit(t) for t in texts[i:i + 64]])
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    np.save(sys.argv[2], np.concatenate(out).astype(np.float32))


if __name__ == "__main__":
    main()
