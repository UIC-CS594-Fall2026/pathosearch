"""ANN recall-vs-latency sweep: HNSW efSearch, IVF nprobe, IVF-PQ settings.
Ground truth = exact Flat top-10 for the SAME queries.  Three query regimes:
  same-modal  image->image index   (self-match removed)
  img->text   image queries on the text index   (cross-modal, as the app does)
  txt->img    text queries on the image index
Run:  python -m scripts.ann_sweep   (uses PATHO_INDEX_DIR, default artifacts_v2)
"""
import json, os, time
from pathlib import Path
import numpy as np, faiss, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / os.getenv("PATHO_INDEX_DIR", "artifacts_v2")
I, T = np.load(A / "images.npy").astype("float32"), np.load(A / "texts.npy").astype("float32")
K, N = 10, len(I)
rng = np.random.default_rng(0)
LAT_Q = rng.choice(N, 500, replace=False)

def truth(base, Q, same):
    f = faiss.IndexFlatIP(base.shape[1]); f.add(base)
    k = K + 1 if same else K
    _, ids = f.search(Q, k)
    return ids[:, 1:] if same else ids

def recall(ids, gt, same):
    ids = ids[:, 1:] if same else ids
    return float(np.mean([len(set(a[:K]) & set(b)) / K for a, b in zip(ids, gt)]))

def run(index, Q, gt, same):
    k = K + 1 if same else K
    _, ids = index.search(Q, k)
    r = recall(ids, gt, same)
    t = time.perf_counter()
    for q in Q[LAT_Q]:
        index.search(q[None], k)
    return r, (time.perf_counter() - t) / len(LAT_Q) * 1e3

def hnsw(base, M=32, efc=100):
    ix = faiss.IndexHNSWFlat(base.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    ix.hnsw.efConstruction = efc; ix.add(base); return ix

def ivf(base, nlist, pq=None):
    q = faiss.IndexFlatIP(base.shape[1])
    ix = (faiss.IndexIVFFlat(q, base.shape[1], nlist, faiss.METRIC_INNER_PRODUCT) if pq is None
          else faiss.IndexIVFPQ(q, base.shape[1], nlist, pq[0], pq[1], faiss.METRIC_INNER_PRODUCT))
    ix.train(base); ix.add(base); return ix

regimes = {"same_modal_img2img": (I, I, True), "cross_img2text": (T, I, False), "cross_txt2img": (I, T, False)}
rows = []
for name, (base, Q, same) in regimes.items():
    gt = truth(base, Q, same)
    nlist = int(np.sqrt(N))
    for efc in (100, 200):
        h = hnsw(base, 32, efc)
        for ef in (8, 16, 32, 64, 128, 256, 512):
            h.hnsw.efSearch = ef
            r, ms = run(h, Q, gt, same)
            rows.append(dict(regime=name, index=f"hnsw(M32,efC{efc})", param=f"efSearch={ef}", recall10=r, ms=ms))
    v = ivf(base, nlist)
    for npb in (1, 2, 4, 8, 16, 32, 64):
        v.nprobe = npb
        r, ms = run(v, Q, gt, same)
        rows.append(dict(regime=name, index=f"ivf_flat(nlist{nlist})", param=f"nprobe={npb}", recall10=r, ms=ms))
    for (m, b) in ((16, 6), (16, 8), (32, 8), (64, 8)):
        p = ivf(base, nlist, (m, b))
        for npb in (4, 16, 64):
            p.nprobe = npb
            r, ms = run(p, Q, gt, same)
            rows.append(dict(regime=name, index=f"ivf_pq(m{m},{b}bit)", param=f"nprobe={npb}", recall10=r, ms=ms))
    print("done", name, flush=True)

df = pd.DataFrame(rows)
df.to_csv(A / "ann_sweep.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
print(df.round(4).to_string(index=False))
