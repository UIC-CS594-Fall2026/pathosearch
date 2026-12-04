
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from pathosearch.encoder import get_encoder


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

REPRESENTATIONS = [
    "combined_qa",
    "question_only",
    "answer_only",
    "individual_qa_mean",
    "individual_qa_weighted",
]

GENERIC_ANSWERS = {"yes", "no"}
IMAGE_WEIGHTS = [0.25, 0.50, 0.75]

RRF_CONSTANT = 60
RRF_CANDIDATE_K = 100


def load_vectors(path, expected_count=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Vector cache not found: {path}"
        )

    vectors = np.asarray(
        np.load(path),
        dtype=np.float32,
    )

    if vectors.ndim != 2:
        raise ValueError(
            f"Expected 2D vectors in {path}"
        )

    if expected_count is not None and len(vectors) != expected_count:
        raise ValueError(
            f"Vector count mismatch in {path}: "
            f"expected {expected_count}, got {len(vectors)}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            f"Non-finite values found in {path}"
        )

    return np.ascontiguousarray(vectors)


def normalize(vectors):
    vectors = np.asarray(
        vectors,
        dtype=np.float32,
    )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    return vectors / np.maximum(norms, 1e-12)


def load_qa_data(split):
    path = ROOT / "data/manifests/qa_pairs.csv"

    qa = pd.read_csv(path).fillna("")

    required = {
        "image_id",
        "split",
        "question",
        "answer",
    }

    missing = required - set(qa.columns)

    if missing:
        raise ValueError(
            f"QA manifest missing columns: {sorted(missing)}"
        )

    qa["image_id"] = qa["image_id"].astype(str)

    return qa[qa["split"] == split].copy()


def load_evaluation_data(split):
    path = ROOT / "data/manifests/images.csv"

    images = pd.read_csv(path).fillna("")

    required = {
        "image_id",
        "image_path",
        "splits",
    }

    missing = required - set(images.columns)

    if missing:
        raise ValueError(
            f"Image manifest missing columns: {sorted(missing)}"
        )

    images["image_id"] = images["image_id"].astype(str)

    qa = load_qa_data(split)
    available_ids = set(qa["image_id"])

    selected = images[
        (images["splits"] == split)
        & images["image_id"].isin(available_ids)
    ].copy()

    selected = selected.drop_duplicates(
        subset=["image_id"]
    ).reset_index(drop=True)

    selected["image_path"] = selected["image_path"].map(
        lambda value: str(ROOT / value)
    )

    return selected


def build_text_vectors(
    image_ids,
    qa,
    representation,
    cache_name,
):
    cache = (
        ARTIFACTS
        / f"text_{cache_name}_{representation}.npy"
    )

    if cache.exists():
        return load_vectors(
            cache,
            expected_count=len(image_ids),
        )

    encoder = get_encoder()
    groups = qa.groupby("image_id")

    texts = []
    owners = []
    weights = []

    for image_id in image_ids:
        image_id = str(image_id)

        if image_id not in groups.groups:
            raise ValueError(
                f"No QA records for image {image_id}"
            )

        records = groups.get_group(image_id)

        if representation == "combined_qa":
            texts.append(
                " ".join(
                    f"Question: {row.question} Answer: {row.answer}"
                    for row in records.itertuples()
                    if row.question or row.answer
                )
            )

        elif representation == "question_only":
            texts.append(
                " ".join(
                    str(value)
                    for value in records["question"]
                    if str(value).strip()
                )
            )

        elif representation == "answer_only":
            texts.append(
                " ".join(
                    str(value)
                    for value in records["answer"]
                    if str(value).strip()
                )
            )

        elif representation in (
            "individual_qa_mean",
            "individual_qa_weighted",
        ):
            for row in records.itertuples():
                question = str(row.question).strip()
                answer = str(row.answer).strip()

                text = (
                    f"Question: {question} Answer: {answer}"
                ).strip()

                if not question and not answer:
                    continue

                texts.append(text)
                owners.append(image_id)

                weights.append(
                    0.25
                    if (
                        representation == "individual_qa_weighted"
                        and answer.lower() in GENERIC_ANSWERS
                    )
                    else 1.0
                )

        else:
            raise ValueError(
                f"Unsupported representation: {representation}"
            )

    if representation in (
        "individual_qa_mean",
        "individual_qa_weighted",
    ):
        pair_vectors = encoder.texts(
            texts,
            batch_size=32,
        )

        grouped = {}

        for index, (image_id, vector) in enumerate(
            zip(owners, pair_vectors)
        ):
            grouped.setdefault(
                image_id,
                [],
            ).append(
                (vector, weights[index])
            )

        vectors = []

        for image_id in image_ids:
            entries = grouped[str(image_id)]

            weighted_sum = sum(
                vector * weight
                for vector, weight in entries
            )

            total_weight = sum(
                weight
                for _, weight in entries
            )

            vectors.append(
                weighted_sum / total_weight
            )

        vectors = normalize(
            np.asarray(vectors)
        )

    else:
        vectors = encoder.texts(
            texts,
            batch_size=32,
        )

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    if len(vectors) != len(image_ids):
        raise ValueError(
            f"Vector count mismatch for {representation}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Non-finite text embeddings generated"
        )

    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(cache, vectors)

    return vectors


def load_evaluation_images(frame, split):
    cache = ARTIFACTS / f"eval_images_{split}.npy"

    if cache.exists():
        return load_vectors(
            cache,
            expected_count=len(frame),
        )

    encoder = get_encoder()

    vectors = encoder.images(
        frame["image_path"].tolist(),
        batch_size=8,
    )

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    np.save(cache, vectors)

    return vectors


def exact_search(queries, gallery):
    queries = np.ascontiguousarray(
        queries,
        dtype=np.float32,
    )

    gallery = np.ascontiguousarray(
        gallery,
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(
        gallery.shape[1]
    )

    index.add(gallery)

    start = time.perf_counter()

    _, rankings = index.search(
        queries,
        len(gallery),
    )

    elapsed = time.perf_counter() - start

    return rankings, elapsed


def calculate_metrics(ranks):
    ranks = np.asarray(
        ranks,
        dtype=np.int64,
    )

    metrics = {}

    for k in (1, 5, 10):
        metrics[f"recall_at_{k}"] = float(
            np.mean(ranks <= k)
        )

    metrics["mrr_at_10"] = float(
        np.mean(
            np.where(
                ranks <= 10,
                1.0 / ranks,
                0.0,
            )
        )
    )

    metrics["ndcg_at_10"] = float(
        np.mean(
            np.where(
                ranks <= 10,
                1.0 / np.log2(ranks + 1),
                0.0,
            )
        )
    )

    metrics["queries"] = int(len(ranks))

    return metrics


def get_target_ranks(rankings, targets, gallery_size):
    ranks = []

    for target, retrieved in zip(targets, rankings):
        matches = np.where(retrieved == target)[0]

        ranks.append(
            int(matches[0]) + 1
            if len(matches)
            else gallery_size + 1
        )

    return np.asarray(
        ranks,
        dtype=np.int64,
    )


def evaluate_rankings(
    rankings,
    targets,
    gallery_size,
    elapsed,
):
    ranks = get_target_ranks(
        rankings,
        targets,
        gallery_size,
    )

    metrics = calculate_metrics(ranks)

    metrics["exhaustive_ranking_ms_per_query"] = (
        elapsed * 1000 / len(targets)
    )

    return metrics


def rrf_fusion(
    image_rankings,
    text_rankings,
    image_weight,
    candidate_k,
):
    text_weight = 1.0 - image_weight

    query_count, gallery_size = image_rankings.shape

    output = np.empty(
        (query_count, gallery_size),
        dtype=np.int64,
    )

    candidate_k = min(
        candidate_k,
        gallery_size,
    )

    for query_index in range(query_count):
        scores = {}

        for rankings, factor in (
            (image_rankings, image_weight),
            (text_rankings, text_weight),
        ):
            for rank, candidate in enumerate(
                rankings[query_index, :candidate_k],
                start=1,
            ):
                candidate = int(candidate)

                scores[candidate] = (
                    scores.get(candidate, 0.0)
                    + factor / (RRF_CONSTANT + rank)
                )

        ordered = sorted(
            scores,
            key=scores.get,
            reverse=True,
        )

        selected = set(ordered)

        remaining = [
            item
            for item in range(gallery_size)
            if item not in selected
        ]

        output[query_index] = ordered + remaining

    return output


def weighted_similarity_search(
    image_queries,
    text_queries,
    text_gallery,
    image_gallery,
    image_weight,
):
    """
    Both terms are cross-modal:
    image query vs text gallery,
    text query vs image gallery.
    """
    image_to_text_scores = (
        image_queries @ text_gallery.T
    )

    text_to_image_scores = (
        text_queries @ image_gallery.T
    )

    scores = (
        image_weight * image_to_text_scores
        + (1.0 - image_weight) * text_to_image_scores
    )

    return np.argsort(
        -scores,
        axis=1,
    ).astype(np.int64)


def rerank_candidates(
    fused_rankings,
    image_queries,
    text_queries,
    text_gallery,
    image_gallery,
    image_weight,
    candidate_k,
):
    query_count, gallery_size = fused_rankings.shape

    output = np.empty(
        (query_count, gallery_size),
        dtype=np.int64,
    )

    candidate_k = min(
        candidate_k,
        gallery_size,
    )

    for query_index in range(query_count):
        candidates = fused_rankings[
            query_index,
            :candidate_k,
        ]

        image_scores = (
            image_queries[query_index]
            @ text_gallery[candidates].T
        )

        text_scores = (
            text_queries[query_index]
            @ image_gallery[candidates].T
        )

        combined = (
            image_weight * image_scores
            + (1.0 - image_weight) * text_scores
        )

        selected = candidates[
            np.argsort(-combined)
        ]

        selected_set = set(selected.tolist())

        remaining = [
            item
            for item in range(gallery_size)
            if item not in selected_set
        ]

        output[query_index] = np.concatenate(
            [selected, remaining]
        )

    return output


def benchmark_hybrid(
    image_queries,
    text_queries,
    image_gallery,
    text_gallery,
    targets,
    candidate_k,
):
    gallery_size = len(image_gallery)

    # Valid cross-modal baseline 1:
    # evaluation image -> training + evaluation text.
    image_rankings, image_elapsed = exact_search(
        image_queries,
        text_gallery,
    )

    # Valid cross-modal baseline 2:
    # evaluation text -> training + evaluation image.
    text_rankings, text_elapsed = exact_search(
        text_queries,
        image_gallery,
    )

    image_only = evaluate_rankings(
        image_rankings,
        targets,
        gallery_size,
        image_elapsed,
    )

    text_only = evaluate_rankings(
        text_rankings,
        targets,
        gallery_size,
        text_elapsed,
    )

    experiments = []

    for image_weight in IMAGE_WEIGHTS:
        print(
            f"      Image weight={image_weight:.2f}, "
            f"text weight={1-image_weight:.2f}"
        )

        start = time.perf_counter()

        fused = rrf_fusion(
            image_rankings,
            text_rankings,
            image_weight,
            candidate_k,
        )

        rrf_elapsed = time.perf_counter() - start

        rrf_metrics = evaluate_rankings(
            fused,
            targets,
            gallery_size,
            rrf_elapsed,
        )

        start = time.perf_counter()

        weighted = weighted_similarity_search(
            image_queries,
            text_queries,
            text_gallery,
            image_gallery,
            image_weight,
        )

        weighted_elapsed = time.perf_counter() - start

        weighted_metrics = evaluate_rankings(
            weighted,
            targets,
            gallery_size,
            weighted_elapsed,
        )

        start = time.perf_counter()

        reranked = rerank_candidates(
            fused,
            image_queries,
            text_queries,
            text_gallery,
            image_gallery,
            image_weight,
            candidate_k,
        )

        rerank_elapsed = time.perf_counter() - start

        rerank_metrics = evaluate_rankings(
            reranked,
            targets,
            gallery_size,
            rerank_elapsed,
        )

        experiments.append({
            "image_weight": image_weight,
            "text_weight": 1.0 - image_weight,
            "rrf": rrf_metrics,
            "weighted_similarity": weighted_metrics,
            "rrf_then_weighted_rerank": rerank_metrics,
        })

    return {
        "image_to_text": image_only,
        "text_to_image": text_only,
        "hybrid_experiments": experiments,
        "rrf_constant": RRF_CONSTANT,
        "candidate_k": min(
            candidate_k,
            gallery_size,
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=RRF_CANDIDATE_K,
    )

    args = parser.parse_args()

    if args.candidate_k < 10:
        raise ValueError(
            "candidate-k must be at least 10"
        )

    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = pd.read_json(
        ARTIFACTS / "metadata.json"
    ).fillna("")

    train_images = load_vectors(
        ARTIFACTS / "images.npy"
    )

    original_train_texts = load_vectors(
        ARTIFACTS / "texts.npy",
        expected_count=len(metadata),
    )

    if len(metadata) != len(train_images):
        raise ValueError(
            "Metadata and image vector counts do not match"
        )

    pathvqa_mask = (
        metadata["source"]
        .astype(str)
        .eq("PathVQA")
        .to_numpy()
    )

    pathvqa_train = metadata.loc[pathvqa_mask]

    train_image_ids = (
        pathvqa_train["image_id"]
        .astype(str)
        .tolist()
    )

    if len(set(train_image_ids)) != len(train_image_ids):
        raise ValueError(
            "Duplicate PathVQA training image IDs found"
        )

    train_qa = load_qa_data("train")
    eval_qa = load_qa_data(args.split)

    frame = load_evaluation_data(args.split)

    if frame.empty:
        raise ValueError(
            "No evaluation records found"
        )

    eval_image_ids = (
        frame["image_id"]
        .astype(str)
        .tolist()
    )

    overlap = (
        set(train_image_ids)
        & set(eval_image_ids)
    )

    if overlap:
        raise ValueError(
            f"Training/evaluation image overlap: {len(overlap)}"
        )

    eval_images = load_evaluation_images(
        frame,
        args.split,
    )

    if len(eval_images) != len(frame):
        raise ValueError(
            "Evaluation image count mismatch"
        )

    target_ids = np.arange(
        len(metadata),
        len(metadata) + len(frame),
        dtype=np.int64,
    )

    image_gallery = np.concatenate(
        [train_images, eval_images],
        axis=0,
    )

    print(f"Evaluation split: {args.split}")
    print(f"Training gallery records: {len(metadata)}")
    print(f"Evaluation queries: {len(frame)}")
    print(f"Combined gallery records: {len(image_gallery)}")
    print("Evaluation uses cross-modal comparisons only.")

    all_results = []

    for representation in REPRESENTATIONS:
        print(f"\nRepresentation: {representation}")

        train_pathvqa_vectors = build_text_vectors(
            train_image_ids,
            train_qa,
            representation,
            "train",
        )

        eval_text_vectors = build_text_vectors(
            eval_image_ids,
            eval_qa,
            representation,
            args.split,
        )

        train_text_gallery = original_train_texts.copy()

        train_text_gallery[pathvqa_mask] = (
            train_pathvqa_vectors
        )

        text_gallery = np.concatenate(
            [train_text_gallery, eval_text_vectors],
            axis=0,
        )

        if len(text_gallery) != len(image_gallery):
            raise ValueError(
                "Image/text gallery size mismatch"
            )

        if image_gallery.shape[1] != text_gallery.shape[1]:
            raise ValueError(
                "Image/text embedding dimensions do not match"
            )

        result = benchmark_hybrid(
            eval_images,
            eval_text_vectors,
            image_gallery,
            text_gallery,
            target_ids,
            args.candidate_k,
        )

        result["representation"] = representation
        all_results.append(result)

        print(
            json.dumps(result, indent=2)
        )

    output = {
        "split": args.split,
        "model": "vinid/plip",
        "training_gallery": len(metadata),
        "evaluation_queries": len(frame),
        "combined_gallery": len(image_gallery),
        "representations": all_results,
        "evaluation_protocol": {
            "image_to_text": (
                "Evaluation images retrieve from training and "
                "evaluation text records."
            ),
            "text_to_image": (
                "Evaluation texts retrieve from training and "
                "evaluation image records."
            ),
            "hybrid": (
                "Fuses image-to-text and text-to-image rankings. "
                "No same-modality query-to-gallery comparisons."
            ),
            "target": (
                "The paired evaluation record in the combined gallery."
            ),
        },
        "experiment_settings": {
            "image_weights": IMAGE_WEIGHTS,
            "rrf_constant": RRF_CONSTANT,
            "candidate_k": args.candidate_k,
        },
    }

    output_path = (
        ARTIFACTS
        / f"hybrid_retrieval_corrected_{args.split}.json"
    )

    output_path.write_text(
        json.dumps(output, indent=2)
    )

    print("\nCross-modal evaluation complete.")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
