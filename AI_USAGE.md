# AI Usage Disclosure

## Tools

| Tool | Model | Used for |
|---|---|---|
| Claude Code / Claude chat (Anthropic) | Claude (Sonnet 5.5 in the latest sessions; other Claude models may have been used earlier) | Writing and revising code, debugging, evaluation scripts, Streamlit frontend, README and documentation, git/GitHub help |

Note: PLIP (vinid/plip) and FAISS are components of the system, not tools used to develop it.

## Usage summary

| Area | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|
| Debugging / environment | Diagnosed errors (wrong conda env and huggingface-hub version, torch + FAISS OpenMP clash on macOS, stale server on port 8000) | none (commands and fixes) | I ran the fixes in my terminal and confirmed the app started |
| Retrieval pipeline | Wrote and revised text, image and hybrid search, confidence tiers, ranking, keyword (BM25) scoring | `pathosearch/graph.py`, `pathosearch/store.py`, `pathosearch/config.py` | I ran searches with my own queries and test images and reported wrong results; fixes were re-tested |
| Data cleaning | Wrote scripts to clean PathVQA text and assign organ labels (keyword-based, plus predicted for unlabeled images) | `scripts/enrich_manifest.py`, `scripts/rebuild_text.py`, `scripts/predict_organs.py` | I ran the scripts and checked the output; labels are marked as keyword/predicted in the README |
| Evaluation | Wrote the FAISS recall/latency sweep, organ-agreement check, risk-coverage curve, and the contrastive adapter experiment | `scripts/ann_sweep.py`, `scripts/arch_recall.py`, `scripts/risk_coverage.py`, `scripts/adapter.py`, `scripts/adapter_strict.py` | I ran every script; results are in `artifacts_v2/` and the README numbers come from those files |
| Frontend | Redesigned the Streamlit app and theme | `app.py`, `.streamlit/config.toml` | I tested the app in my browser and asked for changes |
| Documentation | Drafted the README and data README | `README.md`, `data/README.md` | I reviewed the wording; limitations (no expert ground truth, proxy labels) are stated |
| Git / GitHub | Suggested commands, prepared the repo (`.gitignore`, staging) | `.gitignore` | I ran the commit and push myself |

## Code written by me

- Earlier parts of the project (before the AI sessions described above) were written before this record was kept, and the AI involvement in them is not fully recorded. These include `pathosearch/api.py`, `data.py`, `encoder.py`, `generation.py`, `index.py`, `retrieval.py`, the dataset and index scripts in `scripts/` (`download_datasets.py`, `extract_pathvqa.py`, `prepare_arch.py`, `prepare_pathmmu.py`, `build_manifest.py`, `build_index.py`, `evaluate_retrieval.py`, `benchmark.py`, `describe.py`, and the analysis scripts), `review_app.py`, and `tests/`.
- I set up the environment, downloaded the datasets (ARCH manually), ran all scripts, tested the app, and decided what to keep.

Most of the code in this repository was written by AI (Claude) and then run, tested and reviewed by me. Course policy on AI use: to be confirmed with the instructor.
