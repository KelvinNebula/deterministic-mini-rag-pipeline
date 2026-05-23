"""Main pipeline orchestration."""

import json
import os
from pathlib import Path
from typing import Optional

from rag_pipeline.stages import StageTracker, PipelineStage
from rag_pipeline.ingest import load_documents
from rag_pipeline.chunking import get_chunks
from rag_pipeline.retrieval import retrieve
from rag_pipeline.answering import generate_answers
from rag_pipeline.evaluation import evaluate_retrieval
from rag_pipeline.grounding import check_grounding
from rag_pipeline.validation import validate_artifacts
from rag_pipeline.fixtures import ensure_sample_fixtures


def run_pipeline(
    kb_dir: str = "kb",
    queries_path: str = "queries.json",
    artifacts_dir: str = "artifacts",
) -> None:
    """Run the complete mini-RAG pipeline.
    
    Args:
        kb_dir: Path to knowledge base directory.
        queries_path: Path to queries.json file.
        artifacts_dir: Path to output artifacts directory.
        
    Raises:
        FileNotFoundError: If required input files don't exist.
        RuntimeError: If pipeline stages are violated.
    """
    tracker = StageTracker()
    
    # Ensure artifacts directory exists
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Mini-RAG Pipeline")
    print("=" * 60)
    
    # INIT
    print(f"\n[INIT] Starting pipeline...")
    tracker.transition(PipelineStage.INIT)
    
    # Ensure sample fixtures exist (non-destructive)
    ensure_sample_fixtures(kb_dir, queries_path)

    # DOCUMENTS_LOADED
    print(f"[DOCUMENTS_LOADED] Loading documents from {kb_dir}...")
    tracker.transition(PipelineStage.DOCUMENTS_LOADED)
    documents = load_documents(kb_dir)
    print(f"  Loaded {len(documents)} document(s)")
    for doc in documents:
        print(f"    - {doc['doc_title']}")
    
    # Load queries
    print(f"[DOCUMENTS_LOADED] Loading queries from {queries_path}...")
    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)
    print(f"  Loaded {len(queries)} query(ies)")
    
    # DOCUMENTS_CHUNKED
    print(f"[DOCUMENTS_CHUNKED] Chunking documents (strategy: paragraph)...")
    tracker.transition(PipelineStage.DOCUMENTS_CHUNKED)
    chunks = get_chunks(documents, strategy="paragraph")
    print(f"  Created {len(chunks)} chunk(s)")
    
    # Save chunks artifact
    with open(Path(artifacts_dir) / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print(f"  Saved artifacts/chunks.json")
    
    # INDEX_BUILT
    print(f"[INDEX_BUILT] Building TF-IDF retrieval index...")
    tracker.transition(PipelineStage.INDEX_BUILT)
    print(f"  Index ready for {len(chunks)} chunks")
    
    # RETRIEVAL_COMPLETE
    print(f"[RETRIEVAL_COMPLETE] Retrieving top chunks for queries...")
    tracker.transition(PipelineStage.RETRIEVAL_COMPLETE)
    retrieval_results = retrieve(queries, chunks)
    print(f"  Retrieved chunks for {len(retrieval_results)} query(ies)")
    
    # Save retrieval artifact
    with open(Path(artifacts_dir) / "retrieval.json", "w", encoding="utf-8") as f:
        json.dump(retrieval_results, f, indent=2)
    print(f"  Saved artifacts/retrieval.json")
    
    # ANSWERS_GENERATED
    print(f"[ANSWERS_GENERATED] Generating answers from retrieved chunks...")
    tracker.transition(PipelineStage.ANSWERS_GENERATED)
    answers = generate_answers(retrieval_results)
    print(f"  Generated {len(answers)} answer(s)")
    
    # Save answers artifact
    with open(Path(artifacts_dir) / "answers.json", "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)
    print(f"  Saved artifacts/answers.json")
    
    # EVALUATION_COMPLETE
    print(f"[EVALUATION_COMPLETE] Evaluating retrieval quality...")
    tracker.transition(PipelineStage.EVALUATION_COMPLETE)
    eval_result = evaluate_retrieval(retrieval_results, queries)
    print(f"  Evaluation complete")
    print(f"  Top-3 hit rate: {eval_result['summary']['top3_hit_rate']:.1%}")
    print(f"    Hits: {eval_result['summary']['hits']}")
    print(f"    Partial hits: {eval_result['summary']['partial_hits']}")
    print(f"    Misses: {eval_result['summary']['misses']}")
    
    # Save eval artifact
    with open(Path(artifacts_dir) / "eval.json", "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2)
    print(f"  Saved artifacts/eval.json")
    
    # VALIDATION_COMPLETE (for grounding check)
    print(f"[VALIDATION_COMPLETE] Checking answer grounding...")
    tracker.transition(PipelineStage.VALIDATION_COMPLETE)
    grounding_result = check_grounding(answers, retrieval_results)
    print(f"  Grounding check complete")
    print(f"    Valid: {grounding_result['summary']['valid_grounding']}")
    print(f"    Invalid: {grounding_result['summary']['invalid_grounding']}")
    
    # Save grounding check artifact
    with open(Path(artifacts_dir) / "grounding_check.json", "w", encoding="utf-8") as f:
        json.dump(grounding_result, f, indent=2)
    print(f"  Saved artifacts/grounding_check.json")
    
    # Chunking comparison
    print(f"[VALIDATION_COMPLETE] Running chunking strategy comparison...")
    fixed_size_chunks = get_chunks(documents, strategy="fixed_size")
    fixed_size_retrieval = retrieve(queries, fixed_size_chunks)
    fixed_size_eval = evaluate_retrieval(fixed_size_retrieval, queries)
    
    comparison = {
        "strategies": [
            {
                "name": "paragraph",
                "top3_hit_rate": eval_result["summary"]["top3_hit_rate"],
                "total_chunks": len(chunks),
                "notes": "Paragraph chunks preserve natural facts and are easier to cite.",
            },
            {
                "name": "fixed_size",
                "top3_hit_rate": fixed_size_eval["summary"]["top3_hit_rate"],
                "total_chunks": len(fixed_size_chunks),
                "notes": "Fixed-size chunks are uniform but may split facts across boundaries.",
            },
        ],
        "brief_tradeoff": (
            "Paragraph chunks are more readable; fixed-size chunks are more uniform "
            "but can split related facts."
        ),
    }
    
    with open(Path(artifacts_dir) / "chunking_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"  Saved artifacts/chunking_comparison.json")
    
    # RESULTS_FINALISED
    print(f"[RESULTS_FINALISED] Validating all artifacts...")
    tracker.transition(PipelineStage.RESULTS_FINALISED)
    is_valid, validation_errors = validate_artifacts(artifacts_dir)
    
    if is_valid:
        print(f"  [OK] All artifacts valid")
    else:
        print(f"  [ERROR] Validation errors:")
        for error in validation_errors:
            print(f"    - {error}")
        raise RuntimeError("Artifact validation failed")
    
    print("\n" + "=" * 60)
    print("[OK] Pipeline complete")
    print("=" * 60)
