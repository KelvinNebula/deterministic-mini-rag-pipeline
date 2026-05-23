"""Artifact validation."""

import json
import os
from pathlib import Path
from typing import Tuple, List


def validate_artifacts(artifacts_dir: str = "artifacts") -> Tuple[bool, List[str]]:
    """Validate all generated artifacts.
    
    Args:
        artifacts_dir: Path to artifacts directory.
        
    Returns:
        Tuple of (is_valid, error_messages).
    """
    errors = []
    artifacts_path = Path(artifacts_dir)
    
    # Check required artifacts exist
    required_files = {
        "chunks.json",
        "retrieval.json",
        "answers.json",
        "eval.json",
        "grounding_check.json",
        "chunking_comparison.json",
    }
    
    for file_name in required_files:
        file_path = artifacts_path / file_name
        if not file_path.exists():
            errors.append(f"Missing artifact: {file_name}")
    
    if errors:
        return False, errors
    
    # Validate JSON files
    json_files = {
        "chunks.json": ("array", ["chunk_id", "doc_title", "section", "text"]),
        "retrieval.json": ("array", ["query_id", "question", "top_k"]),
        "answers.json": ("array", ["query_id", "answer_label", "answer"]),
        "eval.json": ("object", ["records", "summary"]),
        "grounding_check.json": ("object", ["records", "summary"]),
        "chunking_comparison.json": ("object", ["strategies"]),
    }
    
    artifacts_data = {}
    
    for file_name, (expected_type, required_fields) in json_files.items():
        file_path = artifacts_path / file_name
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            artifacts_data[file_name] = data
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON in {file_name}: {e}")
            continue
        except Exception as e:
            errors.append(f"Error reading {file_name}: {e}")
            continue
        
        # Validate structure
        if expected_type == "array" and not isinstance(data, list):
            errors.append(f"{file_name}: Expected array, got {type(data).__name__}")
        elif expected_type == "object" and not isinstance(data, dict):
            errors.append(f"{file_name}: Expected object, got {type(data).__name__}")
        
        # Check required fields
        if expected_type == "array" and isinstance(data, list):
            if data and isinstance(data[0], dict):
                for field in required_fields:
                    if field not in data[0]:
                        errors.append(f"{file_name}: Missing field '{field}' in first record")
        elif expected_type == "object" and isinstance(data, dict):
            for field in required_fields:
                if field not in data:
                    errors.append(f"{file_name}: Missing field '{field}'")
    
    if errors:
        return False, errors
    
    # Validate cross-file consistency
    queries_json_path = Path("queries.json")
    if not queries_json_path.exists():
        errors.append("Missing queries.json")
        return False, errors
    
    try:
        with open(queries_json_path, "r", encoding="utf-8") as f:
            queries = json.load(f)
    except Exception as e:
        errors.append(f"Error reading queries.json: {e}")
        return False, errors
    
    query_ids = {q["query_id"] for q in queries}
    
    # Check retrieval records
    retrieval_data = artifacts_data.get("retrieval.json", [])
    retrieval_query_ids = {r["query_id"] for r in retrieval_data}
    missing_in_retrieval = query_ids - retrieval_query_ids
    if missing_in_retrieval:
        errors.append(
            f"Missing query IDs in retrieval.json: {missing_in_retrieval}"
        )
    
    # Check answers records
    answers_data = artifacts_data.get("answers.json", [])
    answers_query_ids = {a["query_id"] for a in answers_data}
    missing_in_answers = query_ids - answers_query_ids
    if missing_in_answers:
        errors.append(
            f"Missing query IDs in answers.json: {missing_in_answers}"
        )
    
    # Check eval records
    eval_data = artifacts_data.get("eval.json", {})
    if isinstance(eval_data, dict):
        eval_records = eval_data.get("records", [])
        eval_query_ids = {r["query_id"] for r in eval_records}
        missing_in_eval = query_ids - eval_query_ids
        if missing_in_eval:
            errors.append(
                f"Missing query IDs in eval.json: {missing_in_eval}"
            )
    
    # Validate retrieval shape
    for ret in retrieval_data:
        if not isinstance(ret.get("top_k"), list):
            errors.append(f"retrieval.json: Missing or invalid top_k for {ret['query_id']}")
        elif len(ret["top_k"]) > 3:
            errors.append(
                f"retrieval.json: Query {ret['query_id']} has {len(ret['top_k'])} "
                f"chunks (expected <= 3)"
            )
        else:
            for chunk in ret["top_k"]:
                if not isinstance(chunk.get("score"), (int, float)):
                    errors.append(
                        f"retrieval.json: Invalid score for chunk in {ret['query_id']}"
                    )
                if not (0 <= chunk["score"] <= 1):
                    errors.append(
                        f"retrieval.json: Score out of range [0,1] in {ret['query_id']}"
                    )

    # Enforce minimum top_k retrieval count when possible
    # Load chunks.json to determine corpus size
    chunks_data = artifacts_data.get("chunks.json", [])
    total_chunks = len(chunks_data) if isinstance(chunks_data, list) else 0
    if total_chunks >= 3:
        for ret in retrieval_data:
            top_k = ret.get("top_k") or []
            if len(top_k) < 3:
                errors.append(
                    f"retrieval.json: Query {ret['query_id']} returned {len(top_k)} "
                    f"results but total_chunks={total_chunks} (expected at least 3)"
                )
    
    # Validate answer labels
    valid_labels = {"grounded_answer", "insufficient_context", "conflicting_context"}
    for answer in answers_data:
        label = answer.get("answer_label")
        if label not in valid_labels:
            errors.append(
                f"answers.json: Invalid label '{label}' in {answer['query_id']} "
                f"(expected one of {valid_labels})"
            )
        
        # Grounded answers must have citations
        if label == "grounded_answer":
            citations = answer.get("citations", [])
            if not citations:
                errors.append(
                    f"answers.json: Grounded answer {answer['query_id']} has no citations"
                )
            
            # Validate citation format
            import re
            for citation in citations:
                if not re.match(r"\[.+?\s*§\s*.+?\]", citation):
                    errors.append(
                        f"answers.json: Invalid citation format in {answer['query_id']}: "
                        f"{citation}"
                    )

    # Cross-check citations against chunks.json and retrieval results
    # Build set of valid chunk_ids
    valid_chunk_ids = set()
    if isinstance(chunks_data, list):
        for c in chunks_data:
            cid = c.get("chunk_id")
            if cid:
                valid_chunk_ids.add(cid)

    # Build retrieval lookup mapping query_id -> set(chunk_ids)
    retrieval_lookup = {}
    for r in retrieval_data:
        qid = r.get("query_id")
        ids = {c.get("chunk_id") for c in (r.get("top_k") or [])}
        retrieval_lookup[qid] = ids

    import re as _re
    for answer in answers_data:
        qid = answer.get("query_id")
        for citation in answer.get("citations", []):
            m = _re.search(r"\[(.+?)\s*§\s*(.+?)\]", citation)
            if not m:
                continue
            cited_chunk_id = m.group(2).strip()
            # Check chunk exists in chunks.json
            if cited_chunk_id not in valid_chunk_ids:
                errors.append(
                    f"answers.json: Citation {citation} in {qid} refers to unknown chunk_id {cited_chunk_id}"
                )
            # Check citation is among retrieved chunks for same query
            retrieved_ids = retrieval_lookup.get(qid, set())
            if cited_chunk_id not in retrieved_ids:
                errors.append(
                    f"answers.json: Citation {citation} in {qid} refers to chunk not retrieved for this query"
                )
    
    # Validate retrieval statuses
    valid_statuses = {"hit", "partial_hit", "miss"}
    if isinstance(eval_data, dict):
        eval_records = eval_data.get("records", [])
        for record in eval_records:
            status = record.get("retrieval_status")
            if status not in valid_statuses:
                errors.append(
                    f"eval.json: Invalid status '{status}' in {record['query_id']} "
                    f"(expected one of {valid_statuses})"
                )

    # Fail validation if grounding_check.json reports invalid grounding
    grounding_data = artifacts_data.get("grounding_check.json")
    if isinstance(grounding_data, dict):
        summary = grounding_data.get("summary", {})
        invalid_grounding = summary.get("invalid_grounding", 0)
        if invalid_grounding and invalid_grounding > 0:
            errors.append(f"grounding_check.json: {invalid_grounding} grounded answers failed grounding checks")
    
    # Validate eval summary
    if isinstance(eval_data, dict):
        summary = eval_data.get("summary", {})
        required_summary_fields = {
            "top3_hit_rate",
            "total_queries",
            "hits",
            "partial_hits",
            "misses",
        }
        missing_fields = required_summary_fields - set(summary.keys())
        if missing_fields:
            errors.append(f"eval.json: Missing summary fields: {missing_fields}")
    
    if errors:
        return False, errors
    
    return True, []
