"""Risk-coverage for the abstention rule. 'Correct' = top-1 result has the same
(keyword-derived, heuristic) organ as the query record; self excluded; only queries
with an organ label. Confidence = top score or top1-top2 margin.
Run: python -m scripts.risk_coverage
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

A = Path(__file__).resolve().parent.parent / os.getenv("PATHO_INDEX_DIR", "artifacts_v2")
I, T = np.load(A / "images.npy"), np.load(A / "texts.npy")
M = pd.read_json(A / "metadata.json").fillna("")
org = M["organ"].astype(str).values
Q = np.where(org != "")[0]
out, fig = {}, plt.figure(figsize=(7, 4.5))
for name, (qv, base) in {"image->text index": (I, T), "text->image index": (T, I)}.items():
    S = qv[Q] @ base.T
    S[np.arange(len(Q)), Q] = -9  # drop self
    top = np.argsort(-S, axis=1)[:, :2]
    s1 = S[np.arange(len(Q)), top[:, 0]]; s2 = S[np.arange(len(Q)), top[:, 1]]
    ok = (org[top[:, 0]] == org[Q]).astype(float)
    # chance: prob two random labeled rows share organ
    p = pd.Series(org[Q]).value_counts(normalize=True).values; chance = float((p**2).sum())
    for cname, conf in (("score", s1), ("margin", s1 - s2)):
        o = np.argsort(-conf); acc = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
        cov = np.arange(1, len(o) + 1) / len(o)
        plt.plot(cov, acc, label=f"{name}, {cname}")
        out[f"{name} | {cname}"] = {
            "overall_acc": float(ok.mean()), "chance_acc": chance,
            "acc@cov50": float(acc[int(.5*len(o))-1]), "acc@cov20": float(acc[int(.2*len(o))-1]),
            "aurc_risk": float((1 - acc).mean())}
    out[name] = {"queries": int(len(Q)), "mean_top1_score": float(s1.mean()),
                 "frac_score_ge_0.20": float((s1 >= .20).mean())}
plt.xlabel("coverage (fraction answered)"); plt.ylabel("top-1 organ agreement")
plt.title("Risk-coverage (organ agreement is a heuristic proxy)"); plt.legend(fontsize=7); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(A / "risk_coverage.png", dpi=150)
(A / "risk_coverage.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
