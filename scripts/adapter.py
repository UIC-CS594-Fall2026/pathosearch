"""Contrastive linear adapter on frozen PLIP embeddings (numpy, no torch).

Learns W_img, W_txt (init = identity) with a symmetric InfoNCE loss on training pairs,
then scores held-out pairs.  Model selection on a validation split; test never used for
tuning.  Run: python -m scripts.adapter
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / os.getenv("PATHO_INDEX_DIR", "artifacts_v2")

def nrm(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

def recall(S, ks=(1, 5, 10)):
    r = (S > np.diag(S)[:, None]).sum(1)
    return {**{f"R@{k}": float((r < k).mean()) for k in ks}, "MRR": float((1 / (r + 1)).mean())}

def softmax(S, axis):
    S = S - S.max(axis=axis, keepdims=True); e = np.exp(S); return e / e.sum(axis=axis, keepdims=True)

def train(I, T, Iv, Tv, tau=0.05, lr=1e-3, steps=300, wd=1e-2, log=None):
    d = I.shape[1]; n = len(I)
    Wi, Wt = np.eye(d, dtype=np.float32), np.eye(d, dtype=np.float32)
    m = [np.zeros_like(Wi) for _ in range(2)]; v = [np.zeros_like(Wi) for _ in range(2)]
    best = (-1, Wi.copy(), Wt.copy(), 0); Y = np.eye(n, dtype=np.float32)
    for step in range(1, steps + 1):
        ai, at = I @ Wi, T @ Wt
        ni, nt = np.linalg.norm(ai, axis=1, keepdims=True), np.linalg.norm(at, axis=1, keepdims=True)
        zi, zt = ai / ni, at / nt
        S = zi @ zt.T / tau
        dS = ((softmax(S, 1) - Y) + (softmax(S, 0) - Y)) / (2 * n)
        dzi, dzt = dS @ zt / tau, dS.T @ zi / tau
        dai = (dzi - zi * (dzi * zi).sum(1, keepdims=True)) / ni
        dat = (dzt - zt * (dzt * zt).sum(1, keepdims=True)) / nt
        gI = I.T @ dai + wd * (Wi - np.eye(d)); gT = T.T @ dat + wd * (Wt - np.eye(d))
        for k, (W, g) in enumerate(((Wi, gI), (Wt, gT))):
            m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
            W -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        if step % 25 == 0:
            Sv = nrm(Tv @ Wt) @ nrm(Iv @ Wi).T
            score = recall(Sv)["R@10"] + recall(Sv.T)["R@10"]
            if log: print(f"  step {step} val R@10 t2i+i2t = {score:.3f}", file=log, flush=True)
            if score > best[0]: best = (score, Wi.copy(), Wt.copy(), step)
    return best

if __name__ == "__main__":
    I = np.load(A / "images.npy").astype(np.float32); T = np.load(A / "texts.npy").astype(np.float32)
    N = len(I); out = []
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
        rng = np.random.default_rng(seed); p = rng.permutation(N)
        te, va, tr = p[:1180], p[1180:1770], p[1770:]
        t0 = time.time(); score, Wi, Wt, step = train(I[tr], T[tr], I[va], T[va], log=sys.stderr)
        S0 = T[te] @ I[te].T; S1 = nrm(T[te] @ Wt) @ nrm(I[te] @ Wi).T
        row = dict(seed=seed, best_step=step, secs=round(time.time() - t0),
                   base_t2i=recall(S0), base_i2t=recall(S0.T), adapt_t2i=recall(S1), adapt_i2t=recall(S1.T))
        print(json.dumps(row), flush=True); out.append(row)
        np.save(A / f"adapter_Wi_seed{seed}.npy", Wi); np.save(A / f"adapter_Wt_seed{seed}.npy", Wt)
    (A / "adapter_results.json").write_text(json.dumps(out, indent=1))
