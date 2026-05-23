"""Document chunking strategies."""

import re
from typing import List, Dict, Any, Literal


def paragraph_chunking(
    documents: List[Dict[str, Any]],
    max_chunk_size: int = 500,
) -> List[Dict[str, Any]]:
    """Chunk documents by paragraph with fallback to sentence/char splitting.
    
    Args:
        documents: List of document records from ingest.load_documents().
        max_chunk_size: Maximum chunk size in characters.
        
    Returns:
        List of chunk records with fields:
        - chunk_id: Deterministic ID (e.g., "chunk_1")
        - doc_title: Document title
        - section: Document section
        - text: Chunk text
        - start_char: Start position in original body
        - end_char: End position in original body
    """
    chunks = []
    chunk_counter = 0
    
    for doc in documents:
        body = doc["body"]
        
        # Split on double newlines (paragraphs)
        paragraphs = re.split(r"\n\s*\n", body)
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If paragraph is too long, split by sentence
            if len(para) > max_chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current_chunk = ""
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) <= max_chunk_size:
                        current_chunk += sentence + " "
                    else:
                        if current_chunk:
                            chunk_counter += 1
                            start_char = body.find(current_chunk.strip())
                            chunks.append({
                                "chunk_id": f"chunk_{chunk_counter}",
                                "doc_title": doc["doc_title"],
                                "section": doc["section"],
                                "text": current_chunk.strip(),
                                "start_char": start_char if start_char != -1 else 0,
                                "end_char": start_char + len(current_chunk.strip()) if start_char != -1 else len(current_chunk.strip()),
                            })
                        current_chunk = sentence + " "
                
                if current_chunk:
                    chunk_counter += 1
                    start_char = body.find(current_chunk.strip())
                    chunks.append({
                        "chunk_id": f"chunk_{chunk_counter}",
                        "doc_title": doc["doc_title"],
                        "section": doc["section"],
                        "text": current_chunk.strip(),
                        "start_char": start_char if start_char != -1 else 0,
                        "end_char": start_char + len(current_chunk.strip()) if start_char != -1 else len(current_chunk.strip()),
                    })
            else:
                chunk_counter += 1
                start_char = body.find(para)
                chunks.append({
                    "chunk_id": f"chunk_{chunk_counter}",
                    "doc_title": doc["doc_title"],
                    "section": doc["section"],
                    "text": para,
                    "start_char": start_char if start_char != -1 else 0,
                    "end_char": start_char + len(para) if start_char != -1 else len(para),
                })
    
    return chunks


def fixed_size_chunking(
    documents: List[Dict[str, Any]],
    chunk_size: int = 400,
) -> List[Dict[str, Any]]:
    """Chunk documents into fixed-size character chunks.
    
    Args:
        documents: List of document records from ingest.load_documents().
        chunk_size: Target chunk size in characters.
        
    Returns:
        List of chunk records.
    """
    chunks = []
    chunk_counter = 0
    
    for doc in documents:
        body = doc["body"]
        
        for i in range(0, len(body), chunk_size):
            chunk_text = body[i:i + chunk_size]
            if chunk_text.strip():
                chunk_counter += 1
                chunks.append({
                    "chunk_id": f"chunk_{chunk_counter}",
                    "doc_title": doc["doc_title"],
                    "section": doc["section"],
                    "text": chunk_text,
                    "start_char": i,
                    "end_char": min(i + chunk_size, len(body)),
                })
    
    return chunks


def get_chunks(
    documents: List[Dict[str, Any]],
    strategy: Literal["paragraph", "fixed_size"] = "paragraph",
) -> List[Dict[str, Any]]:
    """Get chunks using the specified strategy.
    
    Args:
        documents: List of document records.
        strategy: Chunking strategy to use.
        
    Returns:
        List of chunk records.
    """
    if strategy == "paragraph":
        return paragraph_chunking(documents)
    elif strategy == "fixed_size":
        return fixed_size_chunking(documents)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
