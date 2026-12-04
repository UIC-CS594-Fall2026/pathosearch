
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from pathosearch.encoder import get_encoder


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MANIFEST = DATA / "manifests" / "arch_manifest.csv"

TOP_K = 10
SAMPLE_SIZE = 100
RANDOM_SEED = 42
BATCH_SIZE = 8


def load_vectors(path, expected_count=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Vector cache not found: {path}")

    vectors = np.load(path)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D vectors in {path}")

    if expected_count is not None and len(vectors) != expected_count:
        raise ValueError(
            f"Expected {expected_count} vectors in {path}, "
            f"found {len(vectors)}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite values found in {path}")

    return vectors


def load_arch_manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    frame = pd.read_csv(MANIFEST).fillna("")

    required = {
        "image_id",
        "image_path",
        "caption",
        "source",
        "license",
        "citation",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"ARCH manifest missing columns: {sorted(missing)}"
        )

    frame["image_id"] = frame["image_id"].astype(str)
    frame["image_path"] = frame["image_path"].map(
        lambda value: str((ROOT / str(value)).resolve())
    )

    if frame["image_id"].duplicated().any():
        raise ValueError("Duplicate ARCH image IDs found")

    missing_images = ~frame["image_path"].map(
        lambda value: Path(value).is_file()
    )

    if missing_images.any():
        raise FileNotFoundError(
            f"{missing_images.sum()} ARCH images are missing"
        )

    frame = frame[
        frame["caption"].astype(str).str.strip().ne("")
    ].reset_index(drop=True)

    return frame


def load_pathvqa_gallery():
    metadata_path = ARTIFACTS / "metadata.json"

    metadata = pd.read_json(metadata_path).fillna("")

    required = {"id", "image_id", "image_path", "caption", "source"}

    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Metadata missing columns: {sorted(missing)}"
        )

    mask = metadata["source"].astype(str).eq("PathVQA")

    gallery = metadata.loc[mask].copy().reset_index(drop=True)

    if gallery.empty:
        raise ValueError("No PathVQA records found in metadata")

    train_vectors = load_vectors(
        ARTIFACTS / "text_train_answer_only.npy",
        expected_count=len(gallery),
    )

    return gallery, train_vectors


def load_arch_query_vectors(arch):
    image_cache = ARTIFACTS / "arch_query_images.npy"
    text_cache = ARTIFACTS / "arch_query_texts.npy"

    if image_cache.exists() and text_cache.exists():
        print("Loading cached ARCH query embeddings")

        image_vectors = load_vectors(
            image_cache,
            expected_count=len(arch),
        )

        text_vectors = load_vectors(
            text_cache,
            expected_count=len(arch),
        )

    else:
        print("Encoding ARCH images and captions")

        encoder = get_encoder()

        image_vectors = encoder.images(
            arch["image_path"].tolist(),
            batch_size=BATCH_SIZE,
        )

        text_vectors = encoder.texts(
            arch["caption"].astype(str).tolist(),
            batch_size=32,
        )

        image_vectors = np.ascontiguousarray(
            image_vectors,
            dtype=np.float32,
        )

        text_vectors = np.ascontiguousarray(
            text_vectors,
            dtype=np.float32,
        )

        if len(image_vectors) != len(arch):
            raise ValueError("ARCH image embedding count mismatch")

        if len(text_vectors) != len(arch):
            raise ValueError("ARCH text embedding count mismatch")

        np.save(image_cache, image_vectors)
        np.save(text_cache, text_vectors)

    if image_vectors.shape[1] != text_vectors.shape[1]:
        raise ValueError("ARCH image/text dimensions do not match")

    return image_vectors, text_vectors


def retrieve_candidates(index, queries, top_k):
    scores, indices = index.search(
        np.ascontiguousarray(queries, dtype=np.float32),
        min(top_k, index.ntotal),
    )

    return scores, indices


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    arch = load_arch_manifest()

    gallery, gallery_vectors = load_pathvqa_gallery()

    if len(arch) > SAMPLE_SIZE:
        arch = arch.sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_SEED,
        ).reset_index(drop=True)

    print("ARCH queries:", len(arch))
    print("PathVQA gallery:", len(gallery))

    image_vectors, text_vectors = load_arch_query_vectors(
        load_arch_manifest()
    )

    # Reorder cached vectors to match the sampled ARCH rows.
    full_arch = load_arch_manifest()
    vector_lookup = {
        image_id: position
        for position, image_id in enumerate(full_arch["image_id"])
    }

    query_positions = [
        vector_lookup[image_id]
        for image_id in arch["image_id"]
    ]

    image_queries = image_vectors[query_positions]
    text_queries = text_vectors[query_positions]

    if image_queries.shape[1] != gallery_vectors.shape[1]:
        raise ValueError(
            "ARCH query and PathVQA gallery dimensions do not match"
        )

    index = faiss.IndexFlatIP(gallery_vectors.shape[1])
    index.add(gallery_vectors)

    image_scores, image_indices = retrieve_candidates(
        index,
        image_queries,
        TOP_K,
    )

    text_scores, text_indices = retrieve_candidates(
        index,
        text_queries,
        TOP_K,
    )

    rows = []

    for query_position, query in arch.iterrows():
        candidates = {}

        for mode, scores, indices in (
            ("image", image_scores, image_indices),
            ("text", text_scores, text_indices),
        ):
            for rank, (score, candidate_index) in enumerate(
                zip(
                    scores[query_position],
                    indices[query_position],
                ),
                start=1,
            ):
                candidate_index = int(candidate_index)

                if candidate_index < 0:
                    continue

                entry = candidates.setdefault(
                    candidate_index,
                    {
                        "image_rank": "",
                        "image_similarity": "",
                        "text_rank": "",
                        "text_similarity": "",
                    },
                )

                entry[f"{mode}_rank"] = rank
                entry[f"{mode}_similarity"] = float(score)

        for candidate_index, retrieval in candidates.items():
            candidate = gallery.iloc[candidate_index]

            rows.append({
                "query_id": query["image_id"],
                "query_image_path": query["image_path"],
                "query_caption": query["caption"],
                "candidate_id": candidate["id"],
                "candidate_image_id": candidate["image_id"],
                "candidate_image_path": str(
                    (ROOT / str(candidate["image_path"])).resolve()
                ),
                "candidate_caption": candidate["caption"],
                **retrieval,
                "relevance": "",
                "reviewer_notes": "",
            })

    output = pd.DataFrame(rows)

    output_path = ARTIFACTS / "semantic_review_arch.csv"
    output.to_csv(output_path, index=False)

    summary = {
        "query_dataset": "ARCH",
        "gallery_dataset": "PathVQA train",
        "query_count": len(arch),
        "gallery_count": len(gallery),
        "top_k_per_modality": TOP_K,
        "candidate_pairs": len(output),
        "retrieval_model": "vinid/plip",
        "gallery_representation": "answer_only",
        "random_seed": RANDOM_SEED,
    }

    summary_path = ARTIFACTS / "semantic_review_arch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\nARCH semantic review dataset created.")
    print("Queries:", len(arch))
    print("PathVQA gallery:", len(gallery))
    print("Candidate pairs:", len(output))
    print("Output:", output_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
