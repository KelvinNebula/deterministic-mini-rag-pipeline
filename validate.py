#!/usr/bin/env python
"""Validate all pipeline artifacts."""

import sys
from rag_pipeline.validation import validate_artifacts


if __name__ == "__main__":
    print("=" * 60)
    print("Validating artifacts")
    print("=" * 60)
    
    is_valid, errors = validate_artifacts()
    
    if is_valid:
        print("\n[OK] All validation checks passed")
        print("=" * 60)
        sys.exit(0)
    else:
        print("\n[ERROR] Validation failed with errors:\n")
        for error in errors:
            print(f"  - {error}")
        print("\n" + "=" * 60)
        sys.exit(1)
