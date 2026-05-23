#!/usr/bin/env python
"""Run the mini-RAG pipeline."""

import sys
from rag_pipeline.pipeline import run_pipeline


if __name__ == "__main__":
    try:
        run_pipeline()
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}", file=sys.stderr)
        sys.exit(1)
