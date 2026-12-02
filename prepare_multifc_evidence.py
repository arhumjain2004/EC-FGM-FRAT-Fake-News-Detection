
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(
    "data/external/fact_checking/"
    "domain-adaptation-datasets-for-fact-checking-main/MultiFC"
)
INPUT_FILE = ROOT / "evidence" / "evidence"
OUTPUT_DIR = Path("data/processed/evidence")
OUTPUT_FILE = OUTPUT_DIR / "multifc_evidence_corpus.csv"


def normalize_text(value):
    """Normalize whitespace while preserving the evidence wording."""
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    invalid_records = 0
    missing_fields = 0

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                invalid_records += 1
                continue

            evidence_id = str(item.get("id", "")).strip()
            ref_id = str(item.get("ref_id", "")).strip()
            text = normalize_text(item.get("text", ""))

            if not evidence_id or not ref_id or not text:
                missing_fields += 1
                continue

            records.append({
                "evidence_id": evidence_id,
                "ref_id": ref_id,
                "text": text,
                "char_length": len(text),
            })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No valid evidence records found.")

    original_count = len(df)

    # Remove exact duplicate snippets only when they belong
    # to the same claim. Keep cross-claim provenance intact.
    df = df.drop_duplicates(
        subset=["ref_id", "text"],
        keep="first"
    ).reset_index(drop=True)

    duplicate_count = original_count - len(df)

    # Do not include claim/evidence verdict labels.
    df = df[
        ["evidence_id", "ref_id", "text", "char_length"]
    ]

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("=== MultiFC Evidence Corpus Prepared ===")
    print(f"Valid records read: {original_count:,}")
    print(f"Exact same-claim duplicates removed: {duplicate_count:,}")
    print(f"Invalid JSON records skipped: {invalid_records:,}")
    print(f"Records with missing required fields skipped: {missing_fields:,}")
    print(f"Final corpus records: {len(df):,}")
    print(f"Unique claim references: {df['ref_id'].nunique():,}")
    print(f"Median text length: {df['char_length'].median():.0f}")
    print(f"Minimum text length: {df['char_length'].min():,}")
    print(f"Maximum text length: {df['char_length'].max():,}")
    print(f"Saved to: {OUTPUT_FILE}")
    print("Original MultiFC files were not modified.")
    print("Dataset labels were not included in the corpus.")


if __name__ == "__main__":
    main()