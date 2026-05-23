# Mini RAG Pipeline with Citation-Strict Answers

## Overview

This is not a chatbot. It is a **replayable pipeline** with inspectable stages and generated artifacts. Every step — from document loading to answer generation to evaluation — is deterministic and logged to disk. The default implementation uses no LLM, avoiding API keys, network calls, and non-determinism. Answers are strictly grounded in retrieved chunks and include citation references.

## Pipeline Stages

The pipeline enforces a strict stage ordering (answers are not generated before retrieval completes):

- INIT
- DOCUMENTS_LOADED
- DOCUMENTS_CHUNKED
- INDEX_BUILT
- RETRIEVAL_COMPLETE
- ANSWERS_GENERATED
- EVALUATION_COMPLETE
- VALIDATION_COMPLETE
- RESULTS_FINALISED

## Inputs

### Knowledge Base (`kb/`)
- Plain-text `.txt` files in the `kb/` directory.
- KB filenames and document order must not matter — the pipeline loads and sorts files deterministically.

### Queries (`queries.json`)
- JSON array of query objects. Required fields used by the implementation:
  - `query_id`: unique query identifier
  - `question`: the query text
  - `expected_doc_titles`: list of expected source document titles (used for evaluation)
  - `ground_truth_answer_points`: optional list used only for reference in evaluation (not used for answer generation)

Example:

```json
[
  {
    "query_id": "Q1",
    "question": "How long does it take to withdraw money from my account?",
    "expected_doc_titles": ["Cash withdrawal processing"],
    "ground_truth_answer_points": ["1 to 3 business days"]
  }
]
```

## Outputs / Artifacts

Generated on each run in `artifacts/` (regenerated every run):

- `artifacts/chunks.json`
- `artifacts/retrieval.json`
- `artifacts/answers.json`
- `artifacts/eval.json`
- `artifacts/grounding_check.json`
- `artifacts/chunking_comparison.json`

These artifacts are intermediate inspection points — do not treat them as immutable ground truth.

## Setup

```bash
python -m venv .venv
```

Activate the environment:

**Linux / macOS:**

```bash
source .venv/bin/activate
```

**Windows (cmd):**

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Run the full pipeline:

```bash
python run_pipeline.py
```

Or with Make (optional):

```bash
make run
```

### Windows PowerShell

If `make` is not available on Windows, run the Python commands directly from PowerShell:

```powershell
python run_pipeline.py
python validate.py
```

## Validate

Validate generated artifacts:

```bash
python validate.py
```

Or using Make:

```bash
make validate
```

Validation checks include artifact presence, JSON validity, retrieval shape and scores, controlled vocabulary enforcement, citation format, and evaluation summary fields.

## Design Choices

- Python 3.10+
- scikit-learn TF-IDF for deterministic retrieval
- Paragraph chunking (default) and fixed-size chunking for comparison
- Rule-based, citation-strict answer generation (no LLM by default)
- Deterministic evaluation using `expected_doc_titles`
- Grounding checks via token-overlap and substring heuristics

## Citation Format

Citations must be in the exact format:

```
[document_title §chunk_id]
```

Example:

> Bank withdrawals may take 1 to 3 business days after approval. [Cash withdrawal processing §chunk_2]

## Controlled Vocabularies

Answer labels:
- `grounded_answer`
- `insufficient_context`
- `conflicting_context`

Retrieval statuses:
- `hit`
- `partial_hit`
- `miss`

## Evaluation

Retrieval is evaluated by checking whether `expected_doc_titles` appear in the top 3 retrieved chunks. Summary metrics saved in `artifacts/eval.json` include `top3_hit_rate`, `total_queries`, `hits`, `partial_hits`, and `misses`.

## Grounding Check

Citations must refer only to chunks retrieved for the same query. The grounding check validates citation format, that the cited chunk was retrieved, and that the cited text supports the answer via token-overlap (threshold 0.35) or substring match.

## Chunking Comparison

The pipeline runs retrieval/evaluation for both paragraph and fixed-size chunking and saves results to `artifacts/chunking_comparison.json`.

## Sample Fixtures and Reset

The pipeline will create local sample fixtures only when needed and will not overwrite an existing `kb/` that already contains `.txt` files. If you want to restore the full local sample (4 KB articles and sample `queries.json`), use the reset helper:

```bash
python reset_sample_fixtures.py --force
```

Without `--force` the script will refuse to overwrite existing files and will print instructions. When run without any existing KB, the pipeline will create the sample fixtures automatically.

## Limitations

- Deterministic answer generation is intentionally simple and may be less fluent than an LLM.
- TF-IDF is keyword-based and may miss paraphrases.
- Grounding check is heuristic.

## Repository Structure

```
rag_pipeline/
  __init__.py
  stages.py
  ingest.py
  chunking.py
  retrieval.py
  answering.py
  evaluation.py
  grounding.py
  validation.py
  pipeline.py
  fixtures.py
kb/
queries.json
run_pipeline.py
validate.py
reset_sample_fixtures.py
requirements.txt
Makefile
README.md
artifacts/
```

## Quick Commands

```bash
python run_pipeline.py
python validate.py
python reset_sample_fixtures.py --force  # overwrite local samples
```
