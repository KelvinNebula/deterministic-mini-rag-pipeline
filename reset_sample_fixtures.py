#!/usr/bin/env python
"""Reset local sample fixtures (kb/ and queries.json).

Usage:
  python reset_sample_fixtures.py --force

Without --force the script will not overwrite existing files.
"""

import argparse
import sys
from rag_pipeline.fixtures import restore_sample_fixtures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Overwrite kb/ and queries.json with sample fixtures")
    args = parser.parse_args()

    if not args.force:
        print("This will not overwrite existing files. Use --force to replace fixtures.")
        sys.exit(0)

    try:
        restore_sample_fixtures(force=True)
        print("Sample fixtures reset successfully.")
    except Exception as e:
        print(f"Failed to reset fixtures: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
