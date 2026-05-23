"""Deterministic retrieval evaluation using expected_doc_titles."""

from typing import List, Dict, Any


def evaluate_retrieval(
    retrieval_results: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate retrieval quality using expected_doc_titles.
    
    Args:
        retrieval_results: List of retrieval records.
        queries: List of query records with expected_doc_titles.
        
    Returns:
        Dictionary with:
        - records: List of evaluation records per query
        - summary: Aggregate metrics
    """
    # Build query lookup
    query_lookup = {q["query_id"]: q for q in queries}
    
    records = []
    hits = 0
    partial_hits = 0
    misses = 0
    
    for retrieval_record in retrieval_results:
        query_id = retrieval_record["query_id"]
        query = query_lookup.get(query_id)
        
        if not query:
            continue
        
        expected_doc_titles = set(query.get("expected_doc_titles", []))
        
        # Get retrieved doc titles from top 3
        retrieved_doc_titles = set()
        for chunk in retrieval_record["top_k"]:
            retrieved_doc_titles.add(chunk["doc_title"])
        
        # Determine retrieval status
        matched_titles = expected_doc_titles & retrieved_doc_titles
        
        if len(matched_titles) == len(expected_doc_titles) and len(expected_doc_titles) > 0:
            status = "hit"
            hits += 1
        elif len(matched_titles) > 0:
            status = "partial_hit"
            partial_hits += 1
        else:
            status = "miss"
            misses += 1
        
        records.append({
            "query_id": query_id,
            "expected_doc_titles": list(expected_doc_titles),
            "retrieved_doc_titles_top3": list(retrieved_doc_titles),
            "retrieval_status": status,
            "matched_expected_title": len(matched_titles) > 0,
            "explanation": (
                f"Expected titles: {expected_doc_titles}. "
                f"Retrieved: {retrieved_doc_titles}. "
                f"Match: {matched_titles}"
            ),
        })
    
    total_queries = len(records)
    
    summary = {
        "top3_hit_rate": hits / total_queries if total_queries > 0 else 0.0,
        "total_queries": total_queries,
        "hits": hits,
        "partial_hits": partial_hits,
        "misses": misses,
    }
    
    return {
        "records": records,
        "summary": summary,
    }
