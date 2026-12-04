"""Predict an organ for records with no keyword label: majority vote of the 10 nearest
keyword-labeled records (caption embeddings), kept only when >=70% agree.
Rows are marked organ_method='predicted' so the UI can flag them. Idempotent.
Run: python -m scripts.predict_organs   (edits artifacts_v2/metadata.json)
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / os.getenv("PATHO_INDEX_DIR", "artifacts_v2")
T = np.load(A / "texts.npy")
base = pd.read_csv(ROOT / "data" / "manifest_v2.csv").fillna("")  # keyword labels only
meta = json.load(open(A / "metadata.json"))
assert [r["id"] for r in meta] == base["id"].astype(str).tolist()

org = base["organ"].astype(str).values
lab = np.where(org != "")[0]
unl = np.where(org == "")[0]
sims = T[unl] @ T[lab].T
top = np.argsort(-sims, axis=1)[:, :10]

assigned = 0
for r, o, h in zip(meta, base["organ"], base["organ_method"]):
    r["organ"], r["organ_method"] = o, h  # reset to keyword labels
for row, t in zip(unl, top):
    votes = pd.Series(org[lab[t]]).value_counts()
    if votes.iloc[0] / 10 >= 0.7:
        meta[row]["organ"], meta[row]["organ_method"] = votes.index[0], "predicted"
        assigned += 1
json.dump(meta, open(A / "metadata.json", "w"), indent=2)
print(f"predicted {assigned} of {len(unl)} unlabeled records")
