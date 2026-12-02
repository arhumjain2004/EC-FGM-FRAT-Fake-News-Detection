"""
Prepare model-ready source credibility features and join them to article text.

Run from the project root:
    python preprocessing/prepare_source_features.py

Inputs:
    data/credibility/source_features.csv
    data/processed/articles_with_text.csv

Outputs:
    data/processed/article_source_dataset.csv
    data/processed/source_features_numeric.csv
    data/processed/source_feature_columns.txt

This script does not train a model, fit scalers, infer credibility scores, or
use labels to construct features. It preserves unknown author status explicitly.
"""

from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "data" / "credibility" / "source_features.csv"
ARTICLES_PATH = ROOT / "data" / "processed" / "articles_with_text.csv"
MERGED_PATH = ROOT / "data" / "processed" / "article_source_dataset.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "source_features_numeric.csv"
COLUMNS_PATH = ROOT / "data" / "processed" / "source_feature_columns.txt"

TEXT_CANDIDATES = ("text", "article_text", "content", "news_text", "body")
BINARY_CANDIDATES = (
    "https",
    "publication_date_present",
    "references_present",
)
NON_FEATURE_COLUMNS = {
    "id", "label", "dataset", "news_url", "retrieved_url", "domain",
    "author_names", "extraction_status",
}


def clean_columns(df, name):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"{name} has duplicate column names: {dupes}")
    return df


def find_text_column(df):
    lower_to_actual = {c.lower(): c for c in df.columns}
    for candidate in TEXT_CANDIDATES:
        if candidate in lower_to_actual:
            return lower_to_actual[candidate]
    raise ValueError(
        "Could not find article text column. Expected one of "
        f"{TEXT_CANDIDATES}; found: {df.columns.tolist()}"
    )


def normalize_binary(series):
    """Convert common boolean representations to nullable 0/1."""
    mapping = {
        "1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1,
        "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0,
    }
    def convert(value):
        if pd.isna(value):
            return pd.NA
        key = str(value).strip().lower()
        return mapping.get(key, pd.NA)
    return series.map(convert).astype("Int64")


def main():
    for path in (SOURCE_PATH, ARTICLES_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")

    source = clean_columns(pd.read_csv(SOURCE_PATH, low_memory=False), "source_features")
    articles = clean_columns(pd.read_csv(ARTICLES_PATH, low_memory=False), "articles_with_text")

    for name, df in (("source_features", source), ("articles_with_text", articles)):
        if "id" not in df.columns:
            raise ValueError(f"{name} must contain an 'id' column.")
        df["id"] = df["id"].astype("string").str.strip()
        if df["id"].isna().any() or df["id"].eq("").any():
            raise ValueError(f"{name} contains missing or blank IDs.")
        if df["id"].duplicated().any():
            examples = df.loc[df["id"].duplicated(keep=False), "id"].head(10).tolist()
            raise ValueError(f"{name} contains duplicate IDs, examples: {examples}")

    text_col = find_text_column(articles)
    if "label" not in source.columns:
        raise ValueError("source_features.csv must contain the target 'label' column.")

    # Select only the text and any article-side target/context columns not already
    # represented in source features. Source features remain the canonical metadata.
    article_keep = ["id", text_col]
    for col in ("label", "dataset"):
        if col in articles.columns and col not in source.columns:
            article_keep.append(col)
    article_part = articles[article_keep].copy()
    if text_col != "text":
        article_part = article_part.rename(columns={text_col: "text"})

    merged = source.merge(
        article_part,
        on="id",
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("", "_article"),
    )
    text_matched = int(merged["_merge"].eq("both").sum())
    text_missing = int(merged["text"].isna().sum())
    merged.drop(columns="_merge", inplace=True)

    # If both inputs carry labels, compare them but retain source_features label.
    if "label_article" in merged.columns:
        comparable = merged["label"].notna() & merged["label_article"].notna()
        mismatches = int(
            (merged.loc[comparable, "label"].astype(str).str.strip()
             != merged.loc[comparable, "label_article"].astype(str).str.strip()).sum()
        )
        print(f"Label disagreements between files: {mismatches}")
        merged.drop(columns="label_article", inplace=True)

    # Explicit three-state author encoding: found / not found / unknown.
    if "author_present" in merged.columns:
        author_status = pd.to_numeric(merged["author_present"], errors="coerce")
        merged["author_present_found"] = (author_status == 1).astype("int8")
        merged["author_present_not_found"] = (author_status == 0).astype("int8")
        merged["author_present_unknown"] = author_status.isna().astype("int8")

    # Nullable binary source indicators become numeric floats with NaN retained.
    for col in BINARY_CANDIDATES:
        if col in merged.columns:
            merged[col] = normalize_binary(merged[col]).astype("Float64")

    # One-hot encode source_type. Keep the raw text category in the merged
    # audit dataset, but use only the generated numeric columns as model inputs.
    categorical_features = []
    if "source_type" in merged.columns:
        source_type = merged["source_type"].fillna("unknown").astype(str).str.strip()
        source_type = source_type.replace("", "unknown").str.lower()
        dummies = pd.get_dummies(source_type, prefix="source_type", dtype="int8")
        merged = pd.concat([merged, dummies], axis=1)
        categorical_features = list(dummies.columns)

    # Include any available numeric credibility metadata, but exclude IDs,
    # labels, article text, URLs, raw domain, author names, and audit status.
    numeric_features = []
    for col in ("https", "publication_date_present", "references_present",
                "domain_age", "domain_reputation", "factcheck_history",
                "author_present_found", "author_present_not_found",
                "author_present_unknown"):
        if col in merged.columns:
            numeric_features.append(col)

    # Add one-hot source-type columns.
    feature_columns = numeric_features + categorical_features
    if not feature_columns:
        raise ValueError("No usable numeric/encoded source feature columns found.")

    for col in feature_columns:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    # Save full joined/audit table and numeric feature matrix with IDs for alignment.
    MERGED_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED_PATH, index=False)
    feature_table = merged[["id"] + feature_columns].copy()
    feature_table.to_csv(FEATURES_PATH, index=False)
    COLUMNS_PATH.write_text("\n".join(feature_columns) + "\n", encoding="utf-8")

    print("=" * 60)
    print("SOURCE FEATURE PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Source feature rows:       {len(source)}")
    print(f"Article text rows:         {len(articles)}")
    print(f"Rows with matched text:    {text_matched}")
    print(f"Rows with missing text:    {text_missing}")
    print(f"Text column used:          {text_col}")
    print(f"Output joined dataset:     {MERGED_PATH.relative_to(ROOT)}")
    print(f"Output numeric features:   {FEATURES_PATH.relative_to(ROOT)}")
    print(f"Feature columns:           {feature_columns}")
    print("\nMissing values in model feature columns:")
    print(feature_table[feature_columns].isna().sum().to_string())
    print("\nAuthor state indicators:")
    for col in ("author_present_found", "author_present_not_found",
                "author_present_unknown"):
        if col in feature_table.columns:
            print(f"  {col}: {int(feature_table[col].sum())}")


if __name__ == "__main__":
    main()
