"""
Create reproducible stratified train/validation/test splits for the text model.

Run from project root:
    python preprocessing/create_splits.py

Input:
    data/processed/article_source_dataset.csv

Outputs:
    data/processed/splits/train.csv
    data/processed/splits/validation.csv
    data/processed/splits/test.csv
    data/processed/splits/split_summary.csv

Only records with non-empty article text and valid binary labels are included.
The external evaluation datasets are not read or modified.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "article_source_dataset.csv"
OUT_DIR = ROOT / "data" / "processed" / "splits"

SEED = 42
TRAIN_FRAC = 0.80
VAL_FRAC = 0.10
TEST_FRAC = 0.10


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH, low_memory=False)
    required = {"id", "text", "label", "dataset"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    df["id"] = df["id"].astype("string").str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    # Keep only usable text and binary labels.
    usable = df["text"].ne("") & df["label"].isin([0, 1]) & df["id"].notna() & df["id"].ne("")
    excluded = int((~usable).sum())
    data = df.loc[usable].copy()
    data["label"] = data["label"].astype("int64")

    if data.empty:
        raise ValueError("No usable records remain after filtering.")
    if data["id"].duplicated().any():
        examples = data.loc[data["id"].duplicated(keep=False), "id"].head(10).tolist()
        raise ValueError(f"Duplicate IDs among usable records: {examples}")

    # Split off 10% test; then split the remaining 90% into 80% train / 10% val.
    train_val, test = train_test_split(
        data,
        test_size=TEST_FRAC,
        random_state=SEED,
        stratify=data["label"],
    )
    val_relative = VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)
    train, val = train_test_split(
        train_val,
        test_size=val_relative,
        random_state=SEED,
        stratify=train_val["label"],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "validation.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    # Build concise split-level label and dataset counts.
    summaries = []
    for split_name, part in (("train", train), ("validation", val), ("test", test)):
        label_counts = part["label"].value_counts().to_dict()
        dataset_counts = part["dataset"].fillna("unknown").value_counts().to_dict()
        summaries.append({
            "split": split_name,
            "rows": len(part),
            "real_label_1": int(label_counts.get(1, 0)),
            "fake_label_0": int(label_counts.get(0, 0)),
            "gossipcop": int(dataset_counts.get("gossipcop", 0)),
            "politifact": int(dataset_counts.get("politifact", 0)),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT_DIR / "split_summary.csv", index=False)

    # Ensure no article ID leaks across splits.
    id_sets = [set(part["id"].astype(str)) for part in (train, val, test)]
    overlap = (
        len(id_sets[0] & id_sets[1])
        + len(id_sets[0] & id_sets[2])
        + len(id_sets[1] & id_sets[2])
    )
    if overlap:
        raise RuntimeError(f"ID overlap detected across splits: {overlap}")

    print("=" * 60)
    print("STRATIFIED SPLIT CREATION COMPLETE")
    print("=" * 60)
    print(f"Input rows:              {len(df)}")
    print(f"Usable text rows:        {len(data)}")
    print(f"Excluded rows:           {excluded}")
    print(f"Random seed:             {SEED}")
    print(f"Train/val/test ratios:   80% / 10% / 10%")
    print(f"Cross-split ID overlaps: {overlap}")
    print("\\nSplit summary:")
    print(summary.to_string(index=False))
    print(f"\\nSaved splits under: {OUT_DIR.relative_to(ROOT)}")
    print("\\nNote: label 1 is treated as real and label 0 as fake based on the current dataset encoding.")


if __name__ == "__main__":
    main()
