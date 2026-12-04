
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from pathosearch.index import make_index


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

REPRESENTATIONS = [
    "combined_qa",
    "question_only",
    "answer_only",
    "individual_qa_mean",
    "individual_qa_weighted",
]

INDEX_TYPES = [
    "flat",
    "hnsw",
    "ivf_flat",
    "ivf_pq",
]


def load_vectors(path):
    vectors = np.load(path)

    if vectors.ndim != 2:
        raise ValueError(
            f"Expected 2D vectors in {path}, got {vectors.shape}"
        )

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    if not np.isfinite(vectors).all():
        raise ValueError(f"Non-finite values found in {path}")

    return vectors


def calculate_metrics(ranks, k=10):
    ranks = np.asarray(ranks, dtype=np.int64)

    if len(ranks) == 0:
        raise ValueError("Cannot calculate metrics without queries")

    metrics = {}

    for cutoff in (1, 5, 10):
        metrics[f"recall_at_{cutoff}"] = float(
            np.mean(ranks <= cutoff)
        )

    reciprocal_ranks = np.where(
        ranks <= k,
        1.0 / ranks,
        0.0,
    )

    ndcg = np.where(
        ranks <= k,
        1.0 / np.log2(ranks + 1),
        0.0,
    )

    metrics[f"mrr_at_{k}"] = float(np.mean(reciprocal_ranks))
    metrics[f"ndcg_at_{k}"] = float(np.mean(ndcg))
    metrics["queries"] = int(len(ranks))

    return metrics


def get_target_ranks(results, targets, gallery_size):
    ranks = []

    for target, retrieved in zip(targets, results):
        matches = np.where(retrieved == target)[0]

        if len(matches):
            ranks.append(int(matches[0]) + 1)
        else:
            ranks.append(gallery_size + 1)

    return np.asarray(ranks, dtype=np.int64)


def calculate_ann_recall(exact_top_k, approximate_results, k):
    overlaps = []

    for exact, approximate in zip(
        exact_top_k,
        approximate_results,
    ):
        exact_set = set(exact.tolist())
        approximate_set = set(approximate.tolist())

        overlaps.append(
            len(exact_set & approximate_set) / max(k, 1)
        )

    return float(np.mean(overlaps))


def exact_ground_truth(queries, gallery, targets, k):
    index = faiss.IndexFlatIP(gallery.shape[1])
    index.add(gallery)

    _, full_results = index.search(
        queries,
        gallery.shape[0],
    )

    exact_ranks = get_target_ranks(
        full_results,
        targets,
        gallery.shape[0],
    )

    top_k = min(k, gallery.shape[0])
    exact_top_k = full_results[:, :top_k].copy()

    return exact_ranks, exact_top_k


def benchmark_ivf_pq_nprobe(
    index,
    queries,
    targets,
    exact_top_k,
    k,
    repeats,
):
    cluster_count = index.nlist

    candidates = [1, 4, 8, 16, cluster_count]

    nprobe_values = sorted({
        min(value, cluster_count)
        for value in candidates
    })

    results = []
    search_k = min(k, index.ntotal)

    for nprobe in nprobe_values:
        index.nprobe = nprobe

        # Warm-up
        index.search(
            queries[:min(5, len(queries))],
            search_k,
        )

        durations = []
        predicted = None

        for _ in range(repeats):
            start = time.perf_counter()

            _, predicted = index.search(
                queries,
                search_k,
            )

            durations.append(
                time.perf_counter() - start
            )

        latency_ms = (
            np.mean(durations) * 1000 / len(queries)
        )

        predicted_ranks = get_target_ranks(
            predicted,
            targets,
            index.ntotal,
        )

        results.append({
            "nprobe": int(nprobe),
            "clusters_searched": int(nprobe),
            "total_clusters": int(cluster_count),
            "target_retrieval": calculate_metrics(
                predicted_ranks,
                k,
            ),
            "ann_recall_at_10_vs_flat": calculate_ann_recall(
                exact_top_k,
                predicted,
                search_k,
            ),
            "mean_query_latency_ms": float(latency_ms),
        })

    return results


def benchmark_index(
    queries,
    gallery,
    targets,
    exact_ranks,
    exact_top_k,
    kind,
    k,
    repeats,
):
    start = time.perf_counter()

    index = make_index(gallery, kind)

    build_seconds = time.perf_counter() - start

    search_k = min(k, len(gallery))

    # Warm-up
    index.search(
        queries[:min(5, len(queries))],
        search_k,
    )

    durations = []
    predicted = None

    for _ in range(repeats):
        start = time.perf_counter()

        _, current_results = index.search(
            queries,
            search_k,
        )

        durations.append(time.perf_counter() - start)
        predicted = current_results

    latency_ms = (
        np.mean(durations) * 1000 / len(queries)
    )

    if kind == "flat":
        predicted_ranks = exact_ranks.copy()
        ann_recall = 1.0

    else:
        predicted_ranks = get_target_ranks(
            predicted,
            targets,
            len(gallery),
        )

        ann_recall = calculate_ann_recall(
            exact_top_k,
            predicted,
            search_k,
        )

    target_metrics = calculate_metrics(
        predicted_ranks,
        k,
    )

    serialized_size = len(
        faiss.serialize_index(index)
    )

    result = {
        "index": kind,
        "target_retrieval": target_metrics,
        "ann_recall_at_10_vs_flat": ann_recall,
        "mean_query_latency_ms": float(latency_ms),
        "build_seconds": float(build_seconds),
        "index_size_mb": float(
            serialized_size / (1024 * 1024)
        ),
        "exact_flat_target_recall_at_10": float(
            np.mean(exact_ranks <= 10)
        ),
    }

    if kind == "ivf_pq":
        result["nprobe_sweep"] = benchmark_ivf_pq_nprobe(
            index,
            queries,
            targets,
            exact_top_k,
            k,
            repeats,
        )

    return result


def benchmark_direction(
    queries,
    gallery,
    targets,
    direction,
    k,
    repeats,
):
    # Use cached embeddings exactly as evaluate_retrieval.py does.
    queries = np.ascontiguousarray(
        queries,
        dtype=np.float32,
    )

    gallery = np.ascontiguousarray(
        gallery,
        dtype=np.float32,
    )

    if queries.ndim != 2 or gallery.ndim != 2:
        raise ValueError("Queries and gallery must be 2D arrays")

    if queries.shape[1] != gallery.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"{queries.shape[1]} vs {gallery.shape[1]}"
        )

    if len(queries) != len(targets):
        raise ValueError(
            "Query count and target count do not match"
        )

    exact_ranks, exact_top_k = exact_ground_truth(
        queries,
        gallery,
        targets,
        k,
    )

    results = []

    for kind in INDEX_TYPES:
        print(f"      Index: {kind}")

        result = benchmark_index(
            queries,
            gallery,
            targets,
            exact_ranks,
            exact_top_k,
            kind,
            k,
            repeats,
        )

        result["direction"] = direction
        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.k < 1:
        raise ValueError("K must be at least 1")

    if args.repeats < 1:
        raise ValueError("Repeats must be at least 1")

    metadata = pd.read_json(
        ARTIFACTS / "metadata.json"
    ).fillna("")

    train_images = load_vectors(
        ARTIFACTS / "images.npy"
    )

    original_train_texts = load_vectors(
        ARTIFACTS / "texts.npy"
    )

    eval_images = load_vectors(
        ARTIFACTS / f"eval_images_{args.split}.npy"
    )

    images_manifest = pd.read_csv(
        ROOT / "data/manifests/images.csv"
    ).fillna("")

    eval_frame = images_manifest[
        images_manifest["splits"] == args.split
    ].copy()

    if len(eval_frame) != len(eval_images):
        raise ValueError(
            "Evaluation image count does not match cached image vectors"
        )

    if len(metadata) != len(train_images):
        raise ValueError(
            "Training metadata and image vector counts do not match"
        )

    if len(metadata) != len(original_train_texts):
        raise ValueError(
            "Training metadata and text vector counts do not match"
        )

    pathvqa_mask = (
        metadata["source"].astype(str).eq("PathVQA").to_numpy()
    )

    train_image_ids = (
        metadata.loc[pathvqa_mask, "image_id"]
        .astype(str)
        .tolist()
    )

    eval_image_ids = (
        eval_frame["image_id"]
        .astype(str)
        .tolist()
    )

    if len(set(eval_image_ids)) != len(eval_image_ids):
        raise ValueError("Duplicate evaluation image IDs found")

    if set(train_image_ids) & set(eval_image_ids):
        raise ValueError(
            "Training and evaluation image IDs overlap"
        )

    image_gallery = np.concatenate(
        [train_images, eval_images],
        axis=0,
    )

    targets = np.arange(
        len(train_images),
        len(train_images) + len(eval_images),
        dtype=np.int64,
    )

    all_results = []

    print(f"Evaluation split: {args.split}")
    print(f"Training gallery: {len(metadata)}")
    print(f"Evaluation images: {len(eval_images)}")
    print(f"PathVQA training images: {len(train_image_ids)}")
    print(f"Representations: {len(REPRESENTATIONS)}")
    print(f"Indexes: {len(INDEX_TYPES)}")

    for representation in REPRESENTATIONS:
        print(f"\nRepresentation: {representation}")

        train_text_path = (
            ARTIFACTS / f"text_train_{representation}.npy"
        )

        eval_text_path = (
            ARTIFACTS / f"text_{args.split}_{representation}.npy"
        )

        if not train_text_path.exists():
            raise FileNotFoundError(train_text_path)

        if not eval_text_path.exists():
            raise FileNotFoundError(eval_text_path)

        train_pathvqa_texts = load_vectors(train_text_path)
        eval_texts = load_vectors(eval_text_path)

        if len(train_pathvqa_texts) != len(train_image_ids):
            raise ValueError(
                f"Training text count mismatch for {representation}"
            )

        if len(eval_texts) != len(eval_images):
            raise ValueError(
                f"Evaluation text count mismatch for {representation}"
            )

        train_text_gallery = original_train_texts.copy()

        train_text_gallery[pathvqa_mask] = train_pathvqa_texts

        text_gallery = np.concatenate(
            [train_text_gallery, eval_texts],
            axis=0,
        )

        if len(text_gallery) != len(image_gallery):
            raise ValueError(
                f"Image/text gallery size mismatch for {representation}"
            )

        print("   Image-to-text benchmark")

        image_to_text = benchmark_direction(
            eval_images,
            text_gallery,
            targets,
            "image_to_text",
            args.k,
            args.repeats,
        )

        print("   Text-to-image benchmark")

        text_to_image = benchmark_direction(
            eval_texts,
            image_gallery,
            targets,
            "text_to_image",
            args.k,
            args.repeats,
        )

        all_results.append({
            "representation": representation,
            "image_to_text": image_to_text,
            "text_to_image": text_to_image,
        })

    output = {
        "split": args.split,
        "model": "vinid/plip",
        "training_gallery": len(metadata),
        "evaluation_queries": len(eval_images),
        "k": args.k,
        "repeats": args.repeats,
        "index_types": INDEX_TYPES,
        "representations": all_results,
    }

    output_path = (
        ARTIFACTS / f"full_index_benchmark_{args.split}.json"
    )

    output_path.write_text(
        json.dumps(output, indent=2)
    )

    print("\nBenchmark complete.")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
