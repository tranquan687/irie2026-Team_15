"""Score the `original`, `clean` and `baseline` query fields with our rebuilt features, to compare with the
team's scores in research/results/cleaning_<task>.json.   python research/exp34/check_original_vs_clean.py <task>"""
import json
import os
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RES))
import metrics as M  # noqa: E402
import retrievers as R  # noqa: E402

if not os.environ.get("MSCLAP_PY"):
    sys.exit("ERROR: MSCLAP_PY is not set. Run `source research/exp34/env.sh` first.")
R.MSCLAP_PY = Path(os.environ["MSCLAP_PY"])
task = sys.argv[1]
labels = M.load_labels(task)
base = [json.loads(l) for l in open(RES / "queries" / f"{task}_baseline.jsonl", encoding="utf-8")]
ret = R.get(task)
out = {"task": task, "n": len(base),
       "baseline_field_equals_clean": sum(r["baseline"] == r["clean"] for r in base),
       "baseline_field_equals_original": sum(r["baseline"] == r["original"] for r in base)}
per, tops = {}, {}
for f in ("original", "baseline"):
    S = ret.score([r[f] for r in base])
    for s, m in S.items():
        tops[f, s] = R.topk(m, ret.ids, 10)
        per[f, s] = np.array([M.metric(task, t, labels[r["query_id"]]) for t, r in zip(tops[f, s], base)])
    out[f] = {s: float(per[f, s].mean()) for s in S}
d = per["baseline", "fused"] - per["original", "fused"]
out["baseline_minus_original"] = list(M.paired_bootstrap(d))
out["changed_queries"] = int((np.abs(d) > 1e-9).sum())
(RES / "results" / f"exp34_{task}_original_vs_clean.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
