"""Sample fixture helpers for local development.

This module creates sample KB files and queries.json when missing or empty,
but never overwrites an existing KB that already contains .txt files unless
the user explicitly requests it via the reset script with --force.
"""

from pathlib import Path
import json
from typing import List


SAMPLE_DOCS = [
    (
        "article_01.txt",
        "Title: Password reset and account recovery\nSection: Account access\n\n"
        "If you forgot your password you can reset it via the account recovery flow. "
        "You will receive an email with a secure link to reset your password. "
        "For additional verification, you may be asked to provide identification details.\n",
    ),
    (
        "article_02.txt",
        "Title: Cash withdrawal processing\nSection: Withdrawal timelines\n\n"
        "Bank withdrawals may take 1 to 3 business days after approval. The exact timeline depends on your bank and the withdrawal method chosen. For standard bank transfers, expect 2-3 business days.\n\n"
        "Express withdrawals via selected payment methods may complete within 24 hours. However, weekends and public holidays are not counted as business days, so a withdrawal initiated on Friday may not appear in your account until the following Tuesday.\n\n"
        "Wire transfers typically process faster than bank transfers but incur higher fees. Cryptocurrency withdrawals depend on network confirmation times and your chosen exchange; these can take anywhere from minutes to hours.\n\n"
        "Always verify your banking details before initiating a withdrawal to avoid delays due to incorrect account information.\n",
    ),
    (
        "article_03.txt",
        "Title: Document verification requirements\nSection: KYC and verification\n\n"
        "To verify your account you may need to submit photo ID and proof of address. Accepted IDs include passports and driving licences. Proof of address must be recent and show your name and address clearly.\n",
    ),
    (
        "article_04.txt",
        "Title: Demo account behaviour\nSection: Practice trading features\n\n"
        "A demo account is a practice trading account funded with virtual money. It allows you to trade and test strategies without risking real funds. Demo accounts replicate real market conditions and pricing, making them ideal for learning the platform.\n\n"
        "You can switch between demo and real accounts without losing your trading history. Each account maintains separate transaction logs and profit/loss records. Demo accounts do not expire, so you can use them indefinitely for practice.\n",
    ),
]

SAMPLE_QUERIES = [
    {
        "query_id": "Q1",
        "question": "How long does it take to withdraw money from my account?",
        "expected_doc_titles": ["Cash withdrawal processing"],
        "ground_truth_answer_points": ["1 to 3 business days"],
    },
    {
        "query_id": "Q2",
        "question": "Can I use a demo account to practice trading?",
        "expected_doc_titles": ["Demo account behaviour"],
        "ground_truth_answer_points": ["practice trading account", "virtual money"],
    },
    {
        "query_id": "Q3",
        "question": "What are the differences between demo and real accounts?",
        "expected_doc_titles": ["Demo account behaviour"],
        "ground_truth_answer_points": ["virtual money", "real accounts", "separate transaction logs"],
    },
    {
        "query_id": "Q4",
        "question": "Do weekends affect withdrawal times?",
        "expected_doc_titles": ["Cash withdrawal processing"],
        "ground_truth_answer_points": ["weekends and public holidays are not counted", "Friday", "Tuesday"],
    },
    {
        "query_id": "Q5",
        "question": "Which withdrawal method is fastest?",
        "expected_doc_titles": ["Cash withdrawal processing"],
        "ground_truth_answer_points": ["Express withdrawals", "24 hours", "Wire transfers"],
    },
]


def ensure_sample_fixtures(kb_dir: str = "kb", queries_path: str = "queries.json") -> None:
    """Ensure sample fixtures exist without overwriting evaluator files.

    Behavior:
    - If `kb/` does not exist: create it and write all 4 sample docs.
    - If `kb/` exists but has no .txt files: write all 4 sample docs.
    - If `kb/` exists and contains .txt files: do not overwrite; if fewer than 4 files, print a warning.
    - If `queries.json` missing: create sample queries.json.
    """
    kb_path = Path(kb_dir)
    queries_file = Path(queries_path)

    # KB handling
    if not kb_path.exists():
        kb_path.mkdir(parents=True, exist_ok=True)
        _write_sample_docs(kb_path)
        print(f"Created sample kb/ with {len(SAMPLE_DOCS)} documents")
    else:
        txt_files = list(kb_path.glob("*.txt"))
        if not txt_files:
            _write_sample_docs(kb_path)
            print(f"kb/ existed but was empty — created {len(SAMPLE_DOCS)} sample documents")
        else:
            if len(txt_files) < len(SAMPLE_DOCS):
                print(
                    f"Warning: kb/ contains only {len(txt_files)} .txt files. "
                    f"The full sample fixture has {len(SAMPLE_DOCS)} documents. Existing kb/ was not modified."
                )

    # Queries handling
    if not queries_file.exists():
        with open(queries_file, "w", encoding="utf-8") as f:
            json.dump(SAMPLE_QUERIES, f, indent=2)
        print("Created sample queries.json")


def _write_sample_docs(kb_path: Path) -> None:
    for fname, content in SAMPLE_DOCS:
        file_path = kb_path / fname
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)


def restore_sample_fixtures(kb_dir: str = "kb", queries_path: str = "queries.json", force: bool = False) -> None:
    """Restore or overwrite sample fixtures.

    If `force` is True, replace existing kb/ .txt files and write queries.json.
    If False, do nothing but print instructions.
    """
    kb_path = Path(kb_dir)
    queries_file = Path(queries_path)

    if not force:
        print("Not overwriting existing files. Use --force to replace fixtures.")
        return

    # Remove existing .txt files in kb/ and write sample docs
    kb_path.mkdir(parents=True, exist_ok=True)
    for f in kb_path.glob("*.txt"):
        try:
            f.unlink()
        except Exception:
            pass
    _write_sample_docs(kb_path)

    # Overwrite queries.json
    with open(queries_file, "w", encoding="utf-8") as f:
        json.dump(SAMPLE_QUERIES, f, indent=2)
    print("Sample fixtures restored (kb/ and queries.json overwritten)")
