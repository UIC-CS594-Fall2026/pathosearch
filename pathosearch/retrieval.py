
import numpy as np

from .config import settings


def fuse(image_results, text_results, weight=0.5, limit=40):
    """Combine two retrieval rankings using weighted Reciprocal Rank Fusion."""
    if not 0 <= weight <= 1:
        raise ValueError("Fusion weight must be between 0 and 1")

    merged = {}

    for results, factor, modality in (
        (image_results, weight, "image"),
        (text_results, 1 - weight, "text"),
    ):
        for rank, item in enumerate(results, start=1):
            key = item["id"]

            if key not in merged:
                merged[key] = {
                    **item,
                    "score": 0.0,
                    "image_rank": None,
                    "text_rank": None,
                }

            merged[key]["score"] += factor / (60 + rank)
            merged[key][f"{modality}_rank"] = rank

    return sorted(
        merged.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:limit]


def enrich_text_candidates(
    results,
    query_vector,
    image_vectors,
    text_vectors,
):
    """
    Add same-modal and cross-modal similarities to text-query candidates.

    The RRF ranking score remains unchanged.
    """
    output = []

    for item in results:
        idx = int(item["row"])

        text_to_image = float(
            np.dot(query_vector, image_vectors[idx])
        )

        text_to_text = float(
            np.dot(query_vector, text_vectors[idx])
        )

        output.append({
            **item,
            "text_to_image_similarity": text_to_image,
            "text_to_text_similarity": text_to_text,
        })

    return output


def weighted_similarity(
    results,
    image_vector,
    text_vector,
    image_vectors,
    text_vectors,
    image_weight=0.5,
):
    """Rank candidates using cross-modal weighted cosine similarity."""
    if not 0 <= image_weight <= 1:
        raise ValueError("Image weight must be between 0 and 1")

    if image_vector is None or text_vector is None:
        raise ValueError(
            "Hybrid weighted similarity requires both query modalities"
        )

    if image_vectors.shape[0] != text_vectors.shape[0]:
        raise ValueError("Image and text vector rows are not aligned")

    text_weight = 1.0 - image_weight
    output = []

    for item in results:
        idx = int(item["row"])

        image_to_text = float(
            np.dot(image_vector, text_vectors[idx])
        )

        text_to_image = float(
            np.dot(text_vector, image_vectors[idx])
        )

        score = (
            image_weight * image_to_text
            + text_weight * text_to_image
        )

        output.append({
            **item,
            "score": score,
            "image_to_text_similarity": image_to_text,
            "text_to_image_similarity": text_to_image,
        })

    return sorted(
        output,
        key=lambda item: item["score"],
        reverse=True,
    )


def rerank(
    results,
    image_vector,
    text_vector,
    image_vectors,
    text_vectors,
    image_weight=0.5,
):
    """Rerank RRF candidates using cross-modal weighted similarity."""
    if not results:
        return []

    return weighted_similarity(
        results=results,
        image_vector=image_vector,
        text_vector=text_vector,
        image_vectors=image_vectors,
        text_vectors=text_vectors,
        image_weight=image_weight,
    )


def assess(results, min_score=None, min_margin=None, score_key="score"):
    """Assess the leading result using a specified score field."""
    if not results:
        return {
            "accepted": False,
            "reason": "no_matches",
            "top_score": None,
            "margin": None,
            "score_type": score_key,
        }

    min_score = (
        settings.min_score if min_score is None else min_score
    )
    min_margin = (
        settings.min_margin if min_margin is None else min_margin
    )

    if score_key not in results[0]:
        return {
            "accepted": False,
            "reason": "score_unavailable",
            "top_score": None,
            "margin": None,
            "score_type": score_key,
        }

    top = float(results[0][score_key])

    margin = (
        top - float(results[1][score_key])
        if len(results) > 1 and score_key in results[1]
        else None
    )

    accepted = (
        top >= min_score
        and (margin is None or margin >= min_margin)
    )

    return {
        "accepted": bool(accepted),
        "reason": (
            "sufficient_similarity"
            if accepted
            else "low_similarity_or_margin"
        ),
        "top_score": top,
        "margin": margin,
        "score_type": score_key,
    }
