"""Leakage-controlled adapter evaluation.
Split: ARCH records grouped by paper (record_id); PathVQA individually.
Test items whose image is >=0.93 cosine to ANY train image (near-duplicate) are dropped
from test, as are items whose caption is >=0.95 cosine to any train caption.
Run: python -m scripts.adapter_strict [seed]
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scripts.adapter import train, recall, nrm, A

I = np.load(A / "images.npy").astype(np.float32); T = np.load(A / "texts.npy").astype(np.float32)
base = pd.read_csv(Path(A).parent / "data" / "manifest_v2.csv").fillna("")
meta = base["metadata"].map(lambda s: json.loads(s) if s else {})
group = np.array([m.get("record_id", f"row{i}") if src == "ARCH" else f"row{i}"
                  for i, (m, src) in enumerate(zip(meta, base["source"]))])
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(seed)
ug = np.unique(group); rng.shuffle(ug)
n = len(ug); g_te, g_va = set(ug[: int(.2 * n)]), set(ug[int(.2 * n): int(.3 * n)])
idx = np.arange(len(I))
te = idx[[g in g_te for g in group]]; va = idx[[g in g_va for g in group]]
tr = idx[[g not in g_te and g not in g_va for g in group]]
print("groups ARCH:", len({g for g in group if not g.startswith("row")}), "train/val/test", len(tr), len(va), len(te))

dup_img = (I[te] @ I[tr].T).max(1) >= 0.93
dup_txt = (T[te] @ T[tr].T).max(1) >= 0.95
keep = ~(dup_img | dup_txt)
print(f"test items dropped as near-duplicates of train: {int((~keep).sum())} of {len(te)} (img {int(dup_img.sum())}, txt {int(dup_txt.sum())})")
te = te[keep]
score, Wi, Wt, step = train(I[tr], T[tr], I[va], T[va])
S0 = T[te] @ I[te].T; S1 = nrm(T[te] @ Wt) @ nrm(I[te] @ Wi).T
res = dict(seed=seed, best_step=step, test_gallery=len(te), chance_R10=10 / len(te),
           base_t2i=recall(S0), base_i2t=recall(S0.T), adapt_t2i=recall(S1), adapt_i2t=recall(S1.T))
print(json.dumps(res, indent=1))
(A / f"adapter_strict_seed{seed}.json").write_text(json.dumps(res, indent=1))
np.save(A / "adapter_Wi.npy", Wi); np.save(A / "adapter_Wt.npy", Wt)
