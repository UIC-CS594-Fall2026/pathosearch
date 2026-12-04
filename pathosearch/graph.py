
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from .config import settings
from .encoder import get_encoder
from .retrieval import (
    fuse,
    enrich_text_candidates,
    weighted_similarity,
    rerank,
    assess,
)
from .store import Store
from .generation import describe


class SearchState(TypedDict, total=False):
    image_path: str | None
    text: str | None
    organ: str | None
    source: str | None
    top_k: int
    mode: str
    fusion_strategy: str
    image_weight: float
    image_vector: object
    text_vector: object
    results: list
    assessment: dict
    attempts: int
    relaxed: bool
    generate: bool
    description: dict


class SearchGraph:
    def __init__(self, store=None):
        self.store = store or Store()
        self.graph = self.build()

    def encode(self, state):
        image = state.get("image_path")
        text = (state.get("text") or "").strip()

        has_image = bool(image)
        has_text = bool(text)

        if not has_image and not has_text:
            raise ValueError("Provide an image or text query")

        mode = (
            "hybrid" if has_image and has_text
            else "image" if has_image
            else "text"
        )

        encoder = get_encoder()

        image_vector = (
            encoder.images([image])[0] if has_image else None
        )

        text_vector = (
            encoder.texts([text])[0] if has_text else None
        )

        strategy = state.get("fusion_strategy", "weighted")

        if strategy not in ("rrf", "weighted", "rrf_rerank"):
            raise ValueError(
                "fusion_strategy must be rrf, weighted, or rrf_rerank"
            )

        image_weight = float(state.get("image_weight", 0.5))

        if not 0 <= image_weight <= 1:
            raise ValueError("image_weight must be between 0 and 1")

        print("\n========== PATHOSEARCH GRAPH ==========")
        print("Detected mode:", mode)
        print("Text query:", repr(text))
        print("Fusion strategy:", strategy)
        print("=======================================\n")

        return {
            "image_vector": image_vector,
            "text_vector": text_vector,
            "mode": mode,
            "fusion_strategy": strategy,
            "image_weight": image_weight,
            "attempts": 0,
            "relaxed": False,
        }

    def retrieve(self, state):
        limit = (
            max(1, state.get("top_k", settings.top_k))
            * settings.candidate_factor
        )

        organ = None if state.get("relaxed") else state.get("organ")
        source = None if state.get("relaxed") else state.get("source")

        if state["mode"] == "image":
            # Same-modal search: the query image against the image index.
            results = self.store.search(
                state["image_vector"],
                "image",
                limit,
                organ=organ,
                source=source,
            )

        elif state["mode"] == "text":
            # Text query searches both the image and text indexes.
            image_results = self.store.search(
                state["text_vector"],
                "image",
                limit,
                organ=organ,
                source=source,
            )

            text_results = self.store.search(
                state["text_vector"],
                "text",
                limit,
                organ=organ,
                source=source,
            )

            results = fuse(
                image_results,
                text_results,
                weight=0.5,
                limit=limit,
            )

            results = self._add_lexical(
                results, state["text"], limit, organ, source
            )

            results = self._add_adapted(
                results, state["text_vector"], limit, organ, source
            )

            results = enrich_text_candidates(
                results,
                state["text_vector"],
                self.store.image_vectors,
                self.store.text_vectors,
            )

            results = self._attach_lexical(results, state["text"])
            results = self._attach_adapted(results, state["text_vector"])

        else:
            # Same-modal searches: image -> image index, text -> text index.
            image_results = self.store.search(
                state["image_vector"],
                "image",
                limit,
                organ=organ,
                source=source,
            )

            text_results = self.store.search(
                state["text_vector"],
                "text",
                limit,
                organ=organ,
                source=source,
            )

            results = fuse(
                image_results,
                text_results,
                weight=state["image_weight"],
                limit=limit * 2,
            )

            results = self._add_lexical(
                results, state["text"], limit, organ, source
            )

            results = self._enrich_hybrid(results, state)

        return {
            "results": results,
            "attempts": state["attempts"] + 1,
        }

    def rank(self, state):
        results = state["results"]

        if state["mode"] == "image":
            return {
                "results": results[
                    :state.get("top_k", settings.top_k)
                ]
            }

        if state["mode"] == "text":
            # Text queries: rank mostly by same-modal text similarity
            # (text -> caption); cross-modal text -> image is the weaker
            # signal, so it only breaks ties. Identical captions
            # (PathVQA repeats the same text across images) are shown once.
            ranked = sorted(
                (
                    {
                        **item,
                        "score": (
                            (1 - settings.lex_weight) * (
                                0.7 * item["text_to_text_similarity"]
                                + 0.3 * item.get(
                                    "adapted_text_to_image",
                                    item["text_to_image_similarity"],
                                )
                            )
                            + settings.lex_weight * item["lexical_score"]
                        ),
                    }
                    for item in results
                ),
                key=lambda item: item["score"],
                reverse=True,
            )

            seen, unique = set(), []

            for item in ranked:
                key = str(item.get("caption", "")).strip().lower()

                if key in seen:
                    continue

                seen.add(key)
                unique.append(item)

            return {
                "results": unique[
                    :state.get("top_k", settings.top_k)
                ]
            }

        strategy = state["fusion_strategy"]

        if strategy == "rrf_rerank":
            results = self._blend_hybrid(results[:20], state)

        elif strategy == "weighted":
            results = self._blend_hybrid(results, state)

        # "rrf" keeps the fused reciprocal-rank order.

        return {
            "results": results[
                :state.get("top_k", settings.top_k)
            ]
        }

    def evaluate(self, state):
        if state["mode"] == "text":
            # Assess using cross-modal text-to-image similarity,
            # not the much smaller RRF score.
            # Judge confidence by the best caption match among the results;
            # the display order also blends exact-word and image evidence,
            # so the first result is not always the closest caption.
            by_caption = sorted(
                state["results"],
                key=lambda item: item["text_to_text_similarity"],
                reverse=True,
            )
            assessment = assess(
                by_caption,
                min_score=settings.min_text_score,
                min_margin=-1.0,
                score_key="text_to_text_similarity",
            )
        elif state["mode"] == "image":
            assessment = assess(
                state["results"],
                min_score=settings.weak_image_score,
            )
            top = assessment["top_score"]
            assessment["tier"] = (
                None if top is None
                else "match" if top >= settings.min_image_score
                else "weak" if top >= settings.weak_image_score
                else "none"
            )
        else:
            assessment = self._assess_hybrid(state["results"])

        return {"assessment": assessment}

    def next_step(self, state):
        if state["assessment"]["accepted"]:
            return "finish"

        can_relax = (
            state["attempts"] <= settings.max_retries
            and not state.get("relaxed")
            and (state.get("organ") or state.get("source"))
        )

        return "relax" if can_relax else "finish"

    def _add_lexical(self, results, text, limit, organ, source):
        """Add exact-word matches that the embedding searches missed."""
        have = {int(item["row"]) for item in results}
        extra = [
            {**item, "score": 0.0, "image_rank": None, "text_rank": None}
            for item in self.store.lexical_search(
                text, limit, organ=organ, source=source
            )
            if int(item["row"]) not in have
        ]
        return results + extra

    def _add_adapted(self, results, text_vector, limit, organ, source):
        """Add the best text->image matches in the adapter-aligned space."""
        scores = self.store.adapter_scores(text_vector)

        if scores is None:
            return results

        have = {int(item["row"]) for item in results}
        extra = []

        for idx in scores.argsort()[::-1]:
            if len(extra) >= limit:
                break

            idx = int(idx)

            if idx in have:
                continue

            record = self.store.metadata.iloc[idx].to_dict()

            if organ and str(record["organ"]).lower() != organ.lower():
                continue

            if source and str(record["source"]).lower() != source.lower():
                continue

            extra.append({
                **record,
                "score": 0.0,
                "row": idx,
                "image_rank": None,
                "text_rank": None,
            })

        return results + extra

    def _attach_adapted(self, results, text_vector):
        scores = self.store.adapter_scores(text_vector)

        if scores is None:
            return results

        return [
            {**item, "adapted_text_to_image": float(scores[int(item["row"])])}
            for item in results
        ]

    def _attach_lexical(self, results, text):
        scores = self.store.lexical_scores(text)
        cover = self.store.lexical_scores(text, kind="coverage")
        return [
            {
                **item,
                "lexical_score": (
                    0.0 if scores is None else float(scores[int(item["row"])])
                ),
                "lexical_coverage": (
                    0.0 if cover is None else float(cover[int(item["row"])])
                ),
            }
            for item in results
        ]

    def _enrich_hybrid(self, results, state):
        text_scores = self.store.lexical_scores(state["text"])
        cover = self.store.lexical_scores(state["text"], kind="coverage")
        out = []

        for item in results:
            idx = int(item["row"])
            out.append({
                **item,
                "image_to_image_similarity": float(
                    state["image_vector"] @ self.store.image_vectors[idx]
                ),
                "text_to_text_similarity": float(
                    state["text_vector"] @ self.store.text_vectors[idx]
                ),
                "lexical_score": (
                    0.0 if text_scores is None else float(text_scores[idx])
                ),
                "lexical_coverage": (
                    0.0 if cover is None else float(cover[idx])
                ),
            })

        return out

    def _blend_hybrid(self, results, state):
        """Blend image and text evidence; each component is min-max scaled
        over the candidate pool so their different ranges are comparable."""
        if not results:
            return results

        def scaled(key):
            values = [float(item[key]) for item in results]
            low, high = min(values), max(values)
            span = (high - low) or 1.0
            return [(v - low) / span for v in values]

        image_part = scaled("image_to_image_similarity")
        text_part = scaled("text_to_text_similarity")
        weight = state["image_weight"]
        lex = settings.lex_weight

        blended = []

        for item, i_part, t_part in zip(results, image_part, text_part):
            text_evidence = (1 - lex) * t_part + lex * float(
                item["lexical_score"]
            )
            blended.append({
                **item,
                "score": weight * i_part + (1 - weight) * text_evidence,
            })

        return sorted(blended, key=lambda it: it["score"], reverse=True)

    def _assess_hybrid(self, results):
        if not results:
            return {
                "accepted": False,
                "reason": "no_matches",
                "top_score": None,
                "margin": None,
                "score_type": "hybrid",
            }

        top = results[0]
        image_sim = float(top["image_to_image_similarity"])
        text_sim = float(top["text_to_text_similarity"])
        accepted = (
            image_sim >= settings.weak_image_score
            or text_sim >= settings.min_text_score
        )

        return {
            "accepted": bool(accepted),
            "reason": (
                "sufficient_similarity" if accepted
                else "low_similarity_or_margin"
            ),
            "top_score": image_sim,
            "text_score": text_sim,
            "margin": None,
            "score_type": "hybrid",
        }

    def generate_description(self, state):
        if not state["assessment"]["accepted"]:
            return {
                "description": {
                    "description": (
                        "Retrieval confidence is too low "
                        "to produce a grounded description."
                    ),
                    "method": "abstain",
                    "references": [],
                }
            }

        return {
            "description": describe(
                state.get("text"),
                state["results"],
                state.get("generate", True),
            )
        }

    def relax(self, state):
        return {"relaxed": True}

    def build(self):
        graph = StateGraph(SearchState)

        graph.add_node("encode", self.encode)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("rank", self.rank)
        graph.add_node("evaluate", self.evaluate)
        graph.add_node("relax", self.relax)
        graph.add_node(
            "generate_description",
            self.generate_description,
        )

        graph.add_edge(START, "encode")
        graph.add_edge("encode", "retrieve")
        graph.add_edge("retrieve", "rank")
        graph.add_edge("rank", "evaluate")

        graph.add_conditional_edges(
            "evaluate",
            self.next_step,
            {
                "finish": "generate_description",
                "relax": "relax",
            },
        )

        graph.add_edge("relax", "retrieve")
        graph.add_edge("generate_description", END)

        return graph.compile()

    def search(self, **kwargs):
        state = self.graph.invoke(kwargs)

        clean_results = [
            {
                key: value
                for key, value in item.items()
                if key != "row"
            }
            for item in state["results"]
        ]

        return {
            "mode": state["mode"],
            "fusion_strategy": state["fusion_strategy"],
            "results": clean_results,
            "assessment": state["assessment"],
            "attempts": state["attempts"],
            "relaxed": state["relaxed"],
            "description": state["description"],
        }
