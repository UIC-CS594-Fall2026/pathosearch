# PathoSearch

Search a library of pathology reference images and captions by image, by description, or both.
It retrieves similar reference cases. It does not diagnose and must not be used for clinical decisions.

Built for CS 594 (Vector Databases): PLIP embeddings, FAISS indexes (Flat, HNSW, IVF-Flat, IVF-PQ),
a LangGraph retrieval flow with a confidence check, a FastAPI backend, and a Streamlit app.

## What it does

- **Image search:** the query image is compared with the library images (same-modality search).
- **Text search:** ranks captions by embedding similarity (PLIP text), exact-word match (BM25-style),
  and a small image-side signal from a learned adapter.
- **Hybrid:** blends image-to-image and text-to-caption evidence with an adjustable weight.
- **Confidence check:** shows a match / weak match / no close match result and abstains instead of
  summarising when nothing in the library is close.
- **Filters:** organ and source. Organ labels are keyword-derived or predicted (see Limitations).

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
- Image search finds the same organ about half the time.

## Data and licensing

Datasets are not included. ARCH is CC BY-NC-SA 4.0 and PathMMU is CC BY-ND 4.0, so check each license before sharing images
or derived files. See `data/README.md` and `AI_USAGE.md`.

## Tests

```bash
pytest -q
```
