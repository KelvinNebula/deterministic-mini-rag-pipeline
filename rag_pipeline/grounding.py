"""Deterministic grounding check for citation validity."""

import re
import string
from typing import List, Dict, Any, Set


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "if", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "will", "with", "you", "your", "i", "me", "my", "we", "us", "our"
}


def tokenize(text: str) -> Set[str]:
    """Tokenize text and remove stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = set(text.split())
    return tokens - STOPWORDS


def parse_citation(citation_text: str) -> tuple:
    """Parse citation in format [doc_title §chunk_id].
    
    Returns:
        Tuple of (doc_title, chunk_id) or (None, None) if invalid.
    """
    match = re.search(r"\[(.+?)\s*§\s*(.+?)\]", citation_text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return None, None


def check_text_support(answer_text: str, cited_chunk_text: str, threshold: float = 0.35) -> bool:
    """Check if answer text is supported by cited chunk using token overlap.
    
    Args:
        answer_text: The answer text without citation.
        cited_chunk_text: The text from the cited chunk.
        threshold: Minimum overlap ratio.
        
    Returns:
        True if overlap is above threshold or answer is substring of chunk.
    """
    # Check substring
    if answer_text.lower() in cited_chunk_text.lower():
        return True
    
    # Check token overlap
    answer_tokens = tokenize(answer_text)
    chunk_tokens = tokenize(cited_chunk_text)
    
    if not answer_tokens:
        return False
    
    overlap = len(answer_tokens & chunk_tokens) / len(answer_tokens)
    return overlap >= threshold


def check_grounding(
    answers: List[Dict[str, Any]],
    retrieval_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Check grounding of answers.
    
    Args:
        answers: List of answer records.
        retrieval_results: List of retrieval records.
        
    Returns:
        Dictionary with:
        - records: List of grounding check records per answer
        - summary: Counts of valid/invalid answers
    """
    # Build retrieval lookup
    retrieval_lookup = {}
    for ret in retrieval_results:
        retrieval_lookup[ret["query_id"]] = ret
    
    records = []
    valid_grounding = 0
    invalid_grounding = 0
    
    for answer in answers:
        query_id = answer["query_id"]
        answer_text = answer["answer"]
        citations = answer.get("citations", [])
        answer_label = answer.get("answer_label", "")
        
        # Skip non-grounded answers
        if answer_label != "grounded_answer":
            records.append({
                "query_id": query_id,
                "answer_label": answer_label,
                "citations": citations,
                "is_valid_grounding": True,
                "issues": [],
            })
            continue
        
        # Check grounding for grounded answers
        issues = []
        is_valid = True
        
        if not citations:
            is_valid = False
            issues.append("Grounded answer has no citations")
        
        # Get retrieved chunks for this query
        retrieval = retrieval_lookup.get(query_id)
        if not retrieval:
            is_valid = False
            issues.append(f"No retrieval results found for query {query_id}")
            records.append({
                "query_id": query_id,
                "answer_label": answer_label,
                "citations": citations,
                "is_valid_grounding": is_valid,
                "issues": issues,
            })
            continue
        
        retrieved_chunks = {chunk["chunk_id"]: chunk for chunk in retrieval["top_k"]}
        
        # Check each citation
        for citation in citations:
            doc_title, chunk_id = parse_citation(citation)
            
            if not doc_title or not chunk_id:
                is_valid = False
                issues.append(f"Invalid citation format: {citation}")
                continue
            
            # Check if chunk was retrieved for this query
            if chunk_id not in retrieved_chunks:
                is_valid = False
                issues.append(
                    f"Citation {citation} refers to chunk not retrieved for this query"
                )
                continue
            
            # Check text support
            chunk = retrieved_chunks[chunk_id]
            chunk_text = chunk["chunk_text"]
            
            # Remove citation from answer to check text support
            answer_without_citation = answer_text.replace(citation, "").strip()
            
            if not check_text_support(answer_without_citation, chunk_text):
                is_valid = False
                issues.append(
                    f"Citation {citation}: answer text not supported by chunk "
                    f"(overlap < 0.35)"
                )
        
        if is_valid:
            valid_grounding += 1
        else:
            invalid_grounding += 1
        
        records.append({
            "query_id": query_id,
            "answer_label": answer_label,
            "citations": citations,
            "is_valid_grounding": is_valid,
            "issues": issues,
        })
    
    return {
        "records": records,
        "summary": {
            "valid_grounding": valid_grounding,
            "invalid_grounding": invalid_grounding,
            "total_answers": len(records),
        },
    }
