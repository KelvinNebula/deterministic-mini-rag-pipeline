"""Document ingestion from kb/ directory."""

import os
from pathlib import Path
from typing import List, Dict, Any


def load_documents(kb_dir: str = "kb") -> List[Dict[str, Any]]:
    """Load all .txt files from kb/ directory.
    
    Args:
        kb_dir: Path to knowledge base directory.
        
    Returns:
        List of document records with fields:
        - doc_title: Title from Title: line
        - section: Section from Section: line
        - body: Remaining content after metadata
        - source_path: Original file path
        
    Raises:
        FileNotFoundError: If kb/ directory does not exist.
        ValueError: If no .txt files found or parsing fails.
    """
    kb_path = Path(kb_dir)
    
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")
    
    # Sort file paths deterministically
    txt_files = sorted([f for f in kb_path.glob("*.txt")])
    
    if not txt_files:
        raise ValueError(f"No .txt files found in {kb_dir}")
    
    documents = []
    
    for file_path in txt_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        lines = content.split("\n")
        
        # Parse Title and Section
        doc_title = None
        section = None
        body_start_idx = 0
        
        for idx, line in enumerate(lines):
            if line.startswith("Title:"):
                doc_title = line.replace("Title:", "").strip()
            elif line.startswith("Section:"):
                section = line.replace("Section:", "").strip()
                body_start_idx = idx + 1
                break
        
        if not doc_title:
            raise ValueError(f"Missing 'Title:' in {file_path}")
        if not section:
            raise ValueError(f"Missing 'Section:' in {file_path}")
        
        # Extract body, skip leading blank lines
        body_lines = lines[body_start_idx:]
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        
        body = "\n".join(body_lines).strip()
        
        documents.append({
            "doc_title": doc_title,
            "section": section,
            "body": body,
            "source_path": str(file_path),
        })
    
    return documents
