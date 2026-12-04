"""Re-embed ONLY the text side from manifest_v2 (cleaned PathVQA text), reuse image
vectors, and build all four FAISS indexes into a new folder (default: artifacts_v2).

Run on a machine with torch/transformers/faiss (your Mac venv):
    python -m scripts.rebuild_text --indexes flat hnsw ivf_flat ivf_pq
Then point the app at it:  PATHO_INDEX_DIR=artifacts_v2 uvicorn pathosearch.api:app
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

from pathosearch.config import settings
from pathosearch.index import make_index, save_index

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest_v2.csv")
ap.add_argument("--old", type=Path, default=ROOT / "artifacts")
ap.add_argument("--output", type=Path, default=ROOT / "artifacts_v2")
ap.add_argument("--indexes", nargs="+", default=["flat", "hnsw", "ivf_flat", "ivf_pq"])
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--indexes-only", action="store_true", help="skip embedding; build FAISS from existing vectors in --output (no torch import)")
a = ap.parse_args()

new = pd.read_csv(a.manifest).fillna("")
old = pd.read_json(a.old / "metadata.json").fillna("")
assert new["id"].astype(str).tolist() == old["id"].astype(str).tolist(), "row order differs from old index"

a.output.mkdir(parents=True, exist_ok=True)
if a.indexes_only:
    images = np.load(a.output / "images.npy")
    texts = np.load(a.output / "texts.npy")
else:
    from pathosearch.encoder import get_encoder  # imports torch; keep out of the FAISS step
    images = np.load(a.old / "images.npy")
    texts = get_encoder().texts(new["caption"].astype(str).tolist(), batch_size=a.batch_size)
    assert texts.shape == images.shape
    np.save(a.output / "images.npy", images)
    np.save(a.output / "texts.npy", texts)

    meta = old.copy()
    for col in ("caption", "organ", "organ_method", "raw_caption"):
        meta[col] = new[col].values
    meta.to_json(a.output / "metadata.json", orient="records", indent=2)
    shutil.copy(a.old / "config.json", a.output / "config.json")
    print("embeddings saved; now run:  python -m scripts.rebuild_text --indexes-only")
    raise SystemExit(0)

for modality, vecs in (("image", images), ("text", texts)):
    for kind in a.indexes:
        idx = make_index(vecs, kind)
        save_index(idx, a.output / f"{modality}_{kind}.faiss")
        print(modality, kind, idx.ntotal)
print("done ->", a.output)
