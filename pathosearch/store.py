
from pathlib import Path
import json

import faiss
import numpy as np
import pandas as pd

import math
import os
import re

from .config import settings
from .index import load_index


class Store:
    def __init__(self, root=None):
        self.root = Path(root or settings.index_dir)

        metadata_path = self.root / "metadata.json"
        image_path = self.root / "images.npy"
        text_path = self.root / "texts.npy"
        config_path = self.root / "config.json"

        for path in (
            metadata_path,
            image_path,
            text_path,
            config_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required index file not found: {path}"
                )

        self.metadata = pd.read_json(
            metadata_path,
            orient="records",
        ).fillna("")

        self.image_vectors = np.load(
            image_path,
            mmap_mode="r",
        )

        self.text_vectors = np.load(
            text_path,
            mmap_mode="r",
        )

        self.indexes = {}

        config = json.loads(config_path.read_text())
        self.model_name = config["model_name"]

        if self.model_name != settings.model_name:
            raise ValueError(
                f"Index was built with {self.model_name}, "
                f"but PLIP_MODEL is {settings.model_name}"
            )

        if len(self.metadata) != len(self.image_vectors):
            raise ValueError(
                "Metadata and image vector counts do not match"
            )

        if len(self.metadata) != len(self.text_vectors):
            raise ValueError(
                "Metadata and text vector counts do not match"
            )

        if self.image_vectors.ndim != 2:
            raise ValueError("Image vectors must be two-dimensional")

        if self.text_vectors.ndim != 2:
            raise ValueError("Text vectors must be two-dimensional")

        if self.image_vectors.shape != self.text_vectors.shape:
            raise ValueError(
                "Image and text vector shapes do not match"
            )

        required_columns = {"id", "image_path", "caption", "organ", "source"}

        missing = required_columns - set(self.metadata.columns)

        if missing:
            raise ValueError(
                f"Metadata is missing columns: {sorted(missing)}"
            )

        if self.metadata["id"].astype(str).duplicated().any():
            raise ValueError("Metadata IDs must be unique")

    def index(self, modality, kind=None):
        if modality not in ("image", "text"):
            raise ValueError("Modality must be image or text")

        kind = kind or settings.index_type
        key = (modality, kind)

        if key not in self.indexes:
            path = self.root / f"{modality}_{kind}.faiss"

            if not path.is_file():
                raise FileNotFoundError(
                    f"FAISS index not found: {path}"
                )

            index = load_index(path)

            if index.ntotal != len(self.metadata):
                raise ValueError(
                    f"{modality} index count does not match metadata"
                )

            expected_dim = (
                self.image_vectors.shape[1]
                if modality == "image"
                else self.text_vectors.shape[1]
            )

            if index.d != expected_dim:
                raise ValueError(
                    f"{modality} index dimension does not match vectors"
                )

            self.indexes[key] = index

        return self.indexes[key]

    def search(
        self,
        vector,
        modality="image",
        limit=40,
        kind=None,
        organ=None,
        source=None,
    ):
        if limit < 1:
            raise ValueError("Search limit must be positive")

        index = self.index(modality, kind)

        query = np.asarray(
            vector,
            dtype=np.float32,
        ).reshape(1, -1)

        if query.shape[1] != index.d:
            raise ValueError(
                "Query vector dimension does not match index"
            )

        filtered = bool(organ or source)

        fetch = (
            index.ntotal
            if filtered
            else min(index.ntotal, limit)
        )

        scores, ids = index.search(query, fetch)

        results = []

        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue

            idx = int(idx)
            record = self.metadata.iloc[idx].to_dict()

            if organ and str(record["organ"]).lower() != organ.lower():
                continue

            if source and str(record["source"]).lower() != source.lower():
                continue

            record["score"] = float(score)
            record["row"] = idx

            results.append(record)

            if len(results) >= limit:
                break

        return results


    # ---- exact-word (lexical) matching, used alongside the embeddings ----
    _STOP = frozenset(
        "a an the of in on at to for with and or by from as is are was were "
        "this that these those show shows showing shown image view".split()
    )

    def _lex(self):
        if not hasattr(self, "_lexdata"):
            def tok(text):
                return [
                    w for w in re.findall(r"[a-z0-9]+", str(text).lower())
                    if len(w) > 1 and w not in self._STOP
                ]

            docs = [tok(c) for c in self.metadata["caption"]]
            counts = [{} for _ in docs]
            df = {}

            for d, cnt in zip(docs, counts):
                for w in d:
                    cnt[w] = cnt.get(w, 0) + 1
                for w in cnt:
                    df[w] = df.get(w, 0) + 1

            n = len(docs)
            idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
            lengths = np.array([len(d) for d in docs], dtype=np.float32)
            self._lexdata = (tok, counts, idf, lengths, float(lengths.mean()))

        return self._lexdata

    def lexical_scores(self, query, kind="bm25"):
        """Exact-word match of the query against every caption, 0-1.

        bm25: IDF-weighted, with term-frequency saturation and caption-length
        normalisation, so a long passage that mentions the words in passing
        does not beat a short caption about them.
        coverage: plain IDF-weighted share of query words present (for display).
        """
        tok, counts, idf, lengths, avg = self._lex()
        words = {w for w in tok(query) if w in idf}

        if not words:
            return None

        denom = sum(idf[w] for w in words)

        if kind == "coverage":
            return np.array(
                [sum(idf[w] for w in words if w in c) / denom for c in counts],
                dtype=np.float32,
            )

        k1, b = 1.2, 0.75
        out = np.zeros(len(counts), dtype=np.float32)

        for i, c in enumerate(counts):
            norm = k1 * (1 - b + b * lengths[i] / avg)
            total = 0.0

            for w in words:
                tf = c.get(w, 0)

                if tf:
                    # capped at 1 so very short captions get no bonus for
                    # holding only the common words in the query
                    total += idf[w] * min(1.0, tf * (k1 + 1) / (tf + norm))

            out[i] = total / denom

        return out

    def lexical_search(self, query, limit=40, organ=None, source=None):
        scores = self.lexical_scores(query)

        if scores is None:
            return []

        results = []

        for idx in np.argsort(-scores):
            if scores[idx] <= 0 or len(results) >= limit:
                break

            record = self.metadata.iloc[int(idx)].to_dict()

            if organ and str(record["organ"]).lower() != organ.lower():
                continue

            if source and str(record["source"]).lower() != source.lower():
                continue

            record["score"] = float(scores[idx])
            record["row"] = int(idx)
            results.append(record)

        return results


    # ---- optional learned adapter (see scripts/adapter.py) ----
    def adapter_scores(self, text_vector):
        """Text query -> every image, in the adapter-aligned space (or None)."""
        if not hasattr(self, "_adapter"):
            wi = self.root / "adapter_Wi.npy"
            wt = self.root / "adapter_Wt.npy"
            on = os.getenv("PATHO_USE_ADAPTER", "1") != "0"

            if on and wi.is_file() and wt.is_file():
                def unit(x):
                    return x / np.linalg.norm(x, axis=1, keepdims=True)

                images = np.asarray(self.image_vectors, dtype=np.float32)
                self._adapter = (
                    unit(images @ np.load(wi)),
                    np.load(wt),
                )
            else:
                self._adapter = None

        if self._adapter is None:
            return None

        adapted_images, wt = self._adapter
        query = np.asarray(text_vector, dtype=np.float32).reshape(1, -1) @ wt
        query = query / np.linalg.norm(query)
        return (adapted_images @ query.T).ravel()
