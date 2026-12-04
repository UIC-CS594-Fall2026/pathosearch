"""Exact-pair caption<->image Recall@K / MRR within each source, with chance baselines.
Uses stored PLIP vectors (artifacts/images.npy, texts.npy); no model download needed.
Run: python -m scripts.arch_recall
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

import os
A = Path(__file__).resolve().parent.parent / os.getenv("PATHO_INDEX_DIR", "artifacts")
I, T = np.load(A / "images.npy"), np.load(A / "texts.npy")
M = pd.read_json(A / "metadata.json").fillna("")

def metrics(S, ks=(1, 5, 10)):
    rank = (S > np.diag(S)[:, None]).sum(1)  # 0-based rank of the true pair
    out = {f"recall@{k}": float((rank < k).mean()) for k in ks}
    out["mrr"] = float((1 / (rank + 1)).mean())
    return out

res = {}
for src in ("ARCH", "PathVQA"):
    ix = np.where(M.source == src)[0]
    S = T[ix] @ I[ix].T  # rows = text queries, cols = images
    n = len(ix)
    res[src] = {
        "gallery": n,
        "chance": {f"recall@{k}": k / n for k in (1, 5, 10)},
        "text_to_image": metrics(S),
        "image_to_text": metrics(S.T),
    }
(A / "arch_recall.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
