
from pathlib import Path

import faiss
import numpy as np


def make_index(vectors, kind="flat"):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Vectors must be a 2D array")

    count, dim = vectors.shape

    if count == 0:
        raise ValueError("No vectors available for indexing")

    if kind == "flat":
        index = faiss.IndexFlatIP(dim)

    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(
            dim, 32, faiss.METRIC_INNER_PRODUCT
        )
        index.hnsw.efConstruction = 100
        index.hnsw.efSearch = 64

    elif kind == "ivf_flat":
        clusters = max(1, min(int(np.sqrt(count)), count // 4))

        index = faiss.IndexIVFFlat(
            faiss.IndexFlatIP(dim),
            dim,
            clusters,
            faiss.METRIC_INNER_PRODUCT,
        )

        index.train(vectors)
        index.nprobe = min(16, clusters)

    elif kind == "ivf_pq":
        if count < 256:
            raise ValueError(
                "IVF-PQ needs at least 256 training vectors"
            )

        clusters = min(
            max(1, int(np.sqrt(count))),
            max(1, count // 40),
        )

        subquantizers = next(
            (m for m in (16, 8, 4, 2, 1) if dim % m == 0),
            1,
        )

        bits_per_code = 6

        index = faiss.IndexIVFPQ(
            faiss.IndexFlatIP(dim),
            dim,
            clusters,
            subquantizers,
            bits_per_code,
            faiss.METRIC_INNER_PRODUCT,
        )

        index.train(vectors)
        index.nprobe = min(16, clusters)

    else:
        raise ValueError(f"Unsupported index type: {kind}")

    index.add(vectors)

    return index


def save_index(index, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path):
    return faiss.read_index(str(path))
