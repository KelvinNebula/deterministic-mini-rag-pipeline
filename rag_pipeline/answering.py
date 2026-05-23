"""Rule-based answer generation from retrieved chunks."""

import string
from typing import List, Dict, Any, Set


# Common English stopwords
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "if", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "will", "with", "you", "your", "i", "me", "my", "we", "us", "our"
}


def tokenize(text: str) -> Set[str]:
    """Tokenize text and remove stopwords."""
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = set(text.split())
    return tokens - STOPWORDS


def compute_overlap(answer_text: str, chunk_text: str) -> float:
    """Compute token overlap between answer and chunk.
    
    Args:
        answer_text: The answer text (without citation).
        chunk_text: The chunk text.
        
    Returns:
        Overlap score (0.0 to 1.0).
    """
    answer_tokens = tokenize(answer_text)
    chunk_tokens = tokenize(chunk_text)
    
    if not answer_tokens:
        return 0.0
    
    overlap = len(answer_tokens & chunk_tokens)
    return overlap / len(answer_tokens)


def is_text_substring(answer_text: str, chunk_text: str, threshold: float = 0.35) -> bool:
    """Check if answer text is supported by chunk using substring or overlap.
    
    Args:
        answer_text: The answer text (without citation).
        chunk_text: The chunk text.
        threshold: Minimum overlap ratio to consider text supported.
        
    Returns:
        True if text is supported.
    """
    # Check if answer text is a substring of chunk
    if answer_text.lower() in chunk_text.lower():
        return True
    
    # Check token overlap
    overlap = compute_overlap(answer_text, chunk_text)
    return overlap >= threshold


def generate_answers(
    retrieval_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Generate answers from retrieved chunks.
    
    Args:
        retrieval_results: List of retrieval records from retrieve().
        
    Returns:
        List of answer records with format:
        {
            "query_id": "Q1",
            "answer_label": "grounded_answer" | "insufficient_context" | "conflicting_context",
            "answer": "...",
            "citations": ["[Title §chunk_id]"],
            "used_chunk_ids": ["chunk_1"]
        }
    """
    answers = []
    
    for retrieval_record in retrieval_results:
        query_id = retrieval_record["query_id"]
        question = retrieval_record["question"]
        top_chunks = retrieval_record["top_k"]
        
        if not top_chunks or all(chunk["score"] < 0.01 for chunk in top_chunks):
            # No relevant chunks found
            answers.append({
                "query_id": query_id,
                "answer_label": "insufficient_context",
                "answer": "The retrieved context is insufficient to answer this question.",
                "citations": [],
                "used_chunk_ids": [],
            })
            continue
        
        # Find the best chunk by score
        best_chunk = top_chunks[0]
        chunk_text = best_chunk["chunk_text"]
        chunk_id = best_chunk["chunk_id"]
        doc_title = best_chunk["doc_title"]
        
        # Extract a sentence from the chunk that's relevant to the question
        sentences = chunk_text.split(". ")
        best_sentence = None
        best_overlap = 0.0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            overlap = compute_overlap(question, sentence)
            if overlap > best_overlap:
                best_overlap = overlap
                best_sentence = sentence
        
        if best_sentence is None or best_overlap < 0.1:
            # No good sentence found
            best_sentence = chunk_text[:200].split(". ")[0] + "."
        
        # Clean up the sentence
        if not best_sentence.endswith((".", "!", "?")):
            best_sentence += "."
        
        citation = f"[{doc_title} §{chunk_id}]"
        answer_text = f"{best_sentence} {citation}"
        
        answers.append({
            "query_id": query_id,
            "answer_label": "grounded_answer",
            "answer": answer_text,
            "citations": [citation],
            "used_chunk_ids": [chunk_id],
        })
    
    return answers
