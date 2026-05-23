"""TF-IDF based retrieval."""

import json
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_retrieval_index(chunks: List[Dict[str, Any]]):
    """Build TF-IDF index from chunks.
    
    Args:
        chunks: List of chunk records.
        
    Returns:
        Tuple of (vectorizer, chunk_texts, chunks).
    """
    # Index text includes doc_title, section, and chunk text
    chunk_texts = [
        f"{chunk['doc_title']} {chunk['section']} {chunk['text']}"
        for chunk in chunks
    ]
    
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=1000,
    )
    vectorizer.fit(chunk_texts)
    
    return vectorizer, chunk_texts, chunks


def retrieve_top_k(
    query: str,
    vectorizer,
    chunk_texts: List[str],
    chunks: List[Dict[str, Any]],
    k: int = 3,
) -> List[Dict[str, Any]]:
    """Retrieve top-k chunks for a query.
    
    Args:
        query: Query text.
        vectorizer: Fitted TfidfVectorizer.
        chunk_texts: List of indexed texts.
        chunks: List of chunk records.
        k: Number of chunks to retrieve.
        
    Returns:
        List of retrieved chunks with rank and score.
    """
    if not chunk_texts:
        return []
    
    query_vec = vectorizer.transform([query])
    chunk_vecs = vectorizer.transform(chunk_texts)
    
    scores = cosine_similarity(query_vec, chunk_vecs)[0]
    
    # Get top-k indices
    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:k]
    
    results = []
    for rank, idx in enumerate(top_indices, 1):
        chunk = chunks[idx]
        results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "doc_title": chunk["doc_title"],
            "score": float(scores[idx]),
            "chunk_text": chunk["text"],
        })
    
    return results


def retrieve(
    queries: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Retrieve top chunks for all queries.
    
    Args:
        queries: List of query records.
        chunks: List of chunk records.
        
    Returns:
        List of retrieval records with format:
        {
            "query_id": "Q1",
            "question": "...",
            "top_k": [...]
        }
    """
    if not chunks:
        return []
    
    vectorizer, chunk_texts, _ = build_retrieval_index(chunks)
    
    retrieval_results = []
    
    for query_record in queries:
        query_id = query_record["query_id"]
        question = query_record["question"]
        
        top_chunks = retrieve_top_k(
            question,
            vectorizer,
            chunk_texts,
            chunks,
            k=3,
        )
        
        retrieval_results.append({
            "query_id": query_id,
            "question": question,
            "top_k": top_chunks,
        })
    
    return retrieval_results
