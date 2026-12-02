"""
Merge author extraction output into source credibility features.

Run from the project root:
    python preprocessing/merge_author_features.py

The author CSV may contain copied URL/article metadata. This script normalizes
column names and merges only author/extraction fields, avoiding duplicate
metadata columns such as new_url or retrieved_url.
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "data" / "credibility" / "source_features_base.csv"
AUTHOR_PATH = ROOT / "data" / "credibility" / "author_features.csv"
OUTPUT_PATH = ROOT / "data" / "credibility" / "source_features.csv"


def normalize_columns(df, label):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    duplicates = df.columns[df.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(
            f"{label} CSV has duplicate column names after trimming spaces: {duplicates}"
        )
    return df


def main():
    for path in (BASE_PATH, AUTHOR_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")

    base = normalize_columns(pd.read_csv(BASE_PATH, low_memory=False), "Base")
    author = normalize_columns(pd.read_csv(AUTHOR_PATH, low_memory=False), "Author")

    for label, df in (("base", base), ("author", author)):
        if "id" not in df.columns:
            raise ValueError(
                f"{label} CSV must contain an 'id' column. "
                f"Columns found: {df.columns.tolist()}"
            )
        df["id"] = df["id"].astype("string").str.strip()
        if df["id"].isna().any() or df["id"].eq("").any():
            raise ValueError(f"{label} CSV contains blank or missing IDs.")
        if df["id"].duplicated().any():
            examples = df.loc[df["id"].duplicated(keep=False), "id"].head(10).tolist()
            raise ValueError(f"Duplicate IDs in {label} CSV, examples: {examples}")

    # Keep only columns that describe author extraction. Any shared columns
    # (new_url, retrieved_url, article text, etc.) are left in the base table.
    author_candidates = [
        c for c in author.columns
        if c != "id"
        and (
            c.lower() == "author_present"
            or c.lower().startswith("author")
            or c.lower().startswith("extraction_status")
            or c.lower().startswith("author_extraction")
        )
    ]
    if not author_candidates:
        raise ValueError(
            "Could not identify author feature columns. "
            f"Author CSV columns: {author.columns.tolist()}"
        )

    # Prefer the extracted result over a pre-existing placeholder.
    if "author_present" in author_candidates and "author_present" in base.columns:
        base = base.drop(columns=["author_present"])

    # Never merge any other overlapping metadata, even if its name was not
    # anticipated; this prevents suffixes and duplicate URL fields.
    merge_cols = [
        c for c in author_candidates
        if c not in base.columns
    ]
    if "author_present" in author_candidates and "author_present" not in merge_cols:
        raise RuntimeError("author_present collision was not resolved as expected.")

    if not merge_cols:
        raise ValueError(
            "No new author feature columns remain to merge. "
            f"Detected candidates: {author_candidates}"
        )

    merged = base.merge(
        author[["id"] + merge_cols],
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    matched = int(merged["_merge"].eq("both").sum())
    unmatched = int(merged["_merge"].eq("left_only").sum())
    merged = merged.drop(columns=["_merge"])

    if "author_present" in merged.columns:
        merged["author_present"] = pd.to_numeric(
            merged["author_present"], errors="coerce"
        ).astype("Int64")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    print("=" * 58)
    print("AUTHOR FEATURE MERGE COMPLETE")
    print("=" * 58)
    print(f"Base rows:             {len(base)}")
    print(f"Author rows:           {len(author)}")
    print(f"Matched base rows:     {matched}")
    print(f"Unmatched base rows:   {unmatched}")
    print(f"Output rows:           {len(merged)}")
    print(f"Merged columns:        {merge_cols}")
    print(f"Author candidates:     {author_candidates}")
    print(f"Output:                {OUTPUT_PATH.relative_to(ROOT)}")
    print("\nauthor_present counts (including NA):")
    print(merged["author_present"].value_counts(dropna=False).sort_index())

    if len(merged) != len(base):
        raise RuntimeError("Unexpected row-count change during merge.")


if __name__ == "__main__":
    main()
