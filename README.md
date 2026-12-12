# PathoSearch

Search a library of pathology reference images and captions by image, by description, or both.
It retrieves similar reference cases. **It does not diagnose and must not be used for clinical decisions.**

Built for CS 594 (Vector Databases) with PLIP embeddings, FAISS indexes (Flat, HNSW, IVF-Flat, IVF-PQ),
a LangGraph retrieval flow with a confidence check, a FastAPI backend, and a Streamlit app.
Data: ARCH and PathVQA (5,907 image-caption records).

**Demo video:** [PathoSearch: Finding Similar Pathology Cases](https://share.vidyard.com/watch/yAtQm4hm5hueX7UoffwpZZ)

## Key findings

- **HNSW and IVF-Flat match exact search** for same-modality queries (recall@10 above 98.9%). Product-quantized
  IVF-PQ loses a lot (37% to 70%), and cross-modal queries are harder for every approximate index.
- **At this size, approximate search saves little:** exact Flat search takes about 0.35 ms per query.
- **A small learned adapter helps cross-modal retrieval** (text to image R@10 14.7% to 41.1%, one run on held-out
  pairs with near-duplicates removed).
- **Absolute quality is modest and there is no expert ground truth.** Image search finds the same organ
  36% to 46% of the time (chance 7.6%). See Limitations.

## Architecture

```
 Streamlit app (app.py)                       FastAPI backend (pathosearch/api.py)
 ┌──────────────────────┐   HTTP: POST /search     ┌───────────────────────────────────────────┐
 │ upload image / type  │ ───────────────────────> │ LangGraph search flow (graph.py)          │
 │ text / hybrid weight │   GET /facets, /image,   │                                           │
 │ organ + source filter│       /health            │ encode ─> retrieve ─> rank ─> evaluate    │
 │ results + confidence │ <─────────────────────── │              ^                    │       │
 └──────────────────────┘     JSON results         │              └──── relax <────────┤       │
                                                   │                  (no good result) │       │
                                                   │                                   v       │
                                                   │                       generate_description│
                                                   └───────┬───────────────────────────┬───────┘
                                                           │                           │
                                     ┌─────────────────────v──────┐      ┌─────────────v────────────┐
                                     │ PLIP encoder (512-d,       │      │ Store (store.py)         │
                                     │ L2-normalized)             │      │ FAISS image + text index │
                                     │ images and text            │      │ metadata, BM25 scores,   │
                                     └────────────────────────────┘      │ adapter weights          │
                                                                         └──────────────────────────┘
```

**The search flow** (each box is a LangGraph node in `pathosearch/graph.py`):

1. **encode:** the query image and/or text goes through PLIP and becomes a normalized 512-d vector.
2. **retrieve:** FAISS returns candidates. Image queries search the image index (image to image). Text queries search both the text index and the image index, and add exact-word (BM25-style) candidates. Hybrid mixes image-to-image and text-to-caption evidence.
3. **rank:** text results are scored by embedding similarity, the exact-word score, and a small adapter signal; duplicate captions are dropped.
4. **evaluate:** a confidence check labels the result match, weak match, or no close match, using similarity cutoffs.
5. **relax:** if organ/source filters left nothing good, the filters are loosened and retrieval runs again.
6. **generate_description:** builds the extractive summary from the matching captions, or abstains when nothing is close.

**Main design choices**

| Choice | Why |
|---|---|
| Image queries search image to image, not image to text | Same-modality matching was far more reliable than PLIP cross-modal matching (the modality gap). |
| Exact-word score added to text search | Embeddings alone ranked loosely related captions above ones containing the query word. |
| Confidence check that can abstain | Raw similarity separates good from bad matches only weakly, so the app says "no close match" instead of showing misleading results. |
| Four FAISS index types, built for both modalities | To benchmark recall and latency against exact search (see Results). |
| Small learned adapter on frozen PLIP vectors | Cheap way to improve text-to-image retrieval without fine-tuning PLIP. |
| FastAPI backend, Streamlit front end | The search logic is separate from the UI, so it can be tested and reused. |
| Extractive summary instead of a generated diagnosis | The tool retrieves reference cases only and makes no claim about the query image. |

## What it does

- **Image search:** the query image is compared with the library images (same-modality search).
- **Text search:** ranks captions by embedding similarity (PLIP text), exact-word match (BM25-style),
  and a small image-side signal from a learned adapter.
- **Hybrid:** blends image-to-image and text-to-caption evidence with an adjustable weight.
- **Confidence check:** shows a match / weak match / no close match result and abstains instead of
  summarising when nothing in the library is close.
- **Filters:** organ and source. Organ labels are keyword-derived or predicted (see Limitations).

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit front end |
| `pathosearch/` | Backend: encoder, FAISS store, LangGraph flow (`graph.py`), FastAPI (`api.py`), config |
| `scripts/` | Data preparation, index building, and all evaluation scripts |
| `review_app.py` | Small tool for collecting expert relevance judgments |
| `tests/` | `pytest` tests |
| `artifacts_v2/` | Index outputs and result files (large files are not in git) |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Get the data (details and licenses in `data/README.md`), then build everything in this order:

```bash
python -m scripts.download_datasets        # PathVQA and PathMMU from Hugging Face (PathMMU is gated)
# ARCH pubmed_set: obtain from its authors and place it at data/arch/pubmed_set/
python -m scripts.extract_pathvqa          # PathVQA parquet -> images + manifests
python -m scripts.prepare_arch             # ARCH -> manifest
python -m scripts.build_manifest           # unified data/manifest.csv
python -m scripts.build_index --indexes flat   # first index in artifacts/ (image vectors)
python -m scripts.enrich_manifest          # cleaned PathVQA text + keyword organ labels -> data/manifest_v2.csv
python -m scripts.rebuild_text             # re-embed text into artifacts_v2/
python -m scripts.rebuild_text --indexes-only  # build all four FAISS indexes (separate step: torch and faiss clash on macOS)
python -m scripts.predict_organs           # optional: predicted organ labels
python -m scripts.adapter_strict           # optional: learned adapter (writes the weights the search uses)
```

## Run

```bash
PATHO_INDEX_DIR=artifacts_v2 uvicorn pathosearch.api:app      # backend
streamlit run app.py                                          # front end (second terminal)
```

On macOS, if the backend aborts with an OpenMP error, start it with `KMP_DUPLICATE_LIB_OK=TRUE`.
Settings are environment variables in `pathosearch/config.py` (cutoffs, exact-word weight, adapter on/off).

## Results (all on the stored PLIP vectors; scripts in `scripts/`)

**Approximate nearest neighbour indexes** (`scripts.ann_sweep`, 5,907 vectors, Recall@10 vs exact Flat):

| Index and setting | image to image | image to text query | text to image query |
|---|---|---|---|
| HNSW efSearch 64 | 99.96% | 77% | 96% |
| HNSW efSearch 256, efConstruction 200 | 99.96% | 95% | 99.9% |
| IVF-Flat nprobe 16 / 64 | 98.9% / 99.98% | 88% / 99.4% | 91% / 99.98% |
| IVF-PQ, 16 subquantizers 6-bit (original) | 37% | 16% | 28% |
| IVF-PQ, 64 subquantizers 8-bit (best tried) | 70% | 40% | 56% |

Cross-modal queries are much harder for approximate indexes than same-modal ones. At this size, exact Flat
search takes about 0.35 ms per query and approximate search saves little. `artifacts_v2/ann_sweep.csv` has the full table.

**Exact-pair caption-to-image retrieval** (`scripts.arch_recall`): ARCH R@10 about 5% (chance 0.3%).
Cleaning the PathVQA question-answer text roughly doubled its text-to-image R@10 (2.9% to 5.6%).

**Learned adapter** (`scripts.adapter_strict`): two small linear maps trained with a contrastive loss on the
frozen PLIP vectors. On held-out pairs with near-duplicates of training items removed (679 pairs, one run),
text to image R@10 rose from 14.7% to 41.1% and image to text from 17.1% to 39.3%.

**Near-duplicates:** 43% of a random test split had a near-duplicate in the training data. Image-to-image
top-1 organ agreement is 46%, or 36% with near-duplicates excluded (chance 7.6%).

**Confidence check** (`scripts.risk_coverage`): the raw similarity score separates right from wrong answers only weakly.
The cutoffs in the app (image 0.85 weak and 0.90 match, text 0.65) were set from these distributions and are not clinically validated.

## Limitations

- Organ agreement is a proxy. Organ labels come from keyword rules and a nearest-neighbour prediction, not from experts.
- No expert relevance judgments exist yet. `review_app.py` can collect them.
- The adapter was tested on the same two datasets it was trained on; it is not shown to generalise to new sources.
- The summary is extractive (it lists the matching captions); it makes no statement about the query image.
- Image search finds the same organ 36% to 46% of the time (the lower number excludes near-duplicates), well above chance but far from reliable.

## Data and licensing

Datasets are not included. ARCH is CC BY-NC-SA 4.0 and PathMMU is CC BY-ND 4.0, so check each license before sharing images
or derived files. See `data/README.md`.

## Tests

```bash
pytest -q
```
