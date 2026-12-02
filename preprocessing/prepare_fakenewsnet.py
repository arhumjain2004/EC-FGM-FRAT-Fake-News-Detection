import pandas as pd
from pathlib import Path


DATA_DIR = Path(
    "data/raw/FakeNewsNet"
)

OUTPUT_FILE = Path(
    "data/processed/all_articles.csv"
)


# ==================================================
# FILE CONFIGURATION
# ==================================================

FILES = {

    "politifact_fake.csv": {
        "dataset": "politifact",
        "label": 0
    },

    "politifact_real.csv": {
        "dataset": "politifact",
        "label": 1
    },

    "gossipcop_fake.csv": {
        "dataset": "gossipcop",
        "label": 0
    },

    "gossipcop_real.csv": {
        "dataset": "gossipcop",
        "label": 1
    }
}


# ==================================================
# LOAD
# ==================================================

all_data = []


for filename, metadata in FILES.items():

    file_path = DATA_DIR / filename

    print(
        f"Loading {file_path}"
    )

    df = pd.read_csv(
        file_path
    )

    # ----------------------------------------------
    # Keep required columns
    # ----------------------------------------------

    df = df[
        [
            "id",
            "news_url",
            "title"
        ]
    ].copy()

    # ----------------------------------------------
    # Add labels
    # ----------------------------------------------

    df["label"] = metadata[
        "label"
    ]

    df["dataset"] = metadata[
        "dataset"
    ]

    # ----------------------------------------------
    # Add fake/real string
    # ----------------------------------------------

    df["label_name"] = df[
        "label"
    ].map({

        0: "fake",

        1: "real"

    })

    all_data.append(df)


# ==================================================
# MERGE
# ==================================================

combined = pd.concat(
    all_data,
    ignore_index=True
)


# ==================================================
# CLEAN
# ==================================================

combined = combined.drop_duplicates(
    subset=["id"]
)

combined["title"] = (
    combined["title"]
    .fillna("")
    .astype(str)
)

combined["news_url"] = (
    combined["news_url"]
    .fillna("")
    .astype(str)
)


# ==================================================
# SAVE
# ==================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

combined.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# INFORMATION
# ==================================================

print("\nDataset created.")

print(
    "Total samples:",
    len(combined)
)

print(
    "\nLabel distribution:"
)

print(
    combined["label_name"]
    .value_counts()
)

print(
    "\nDataset distribution:"
)

print(
    combined["dataset"]
    .value_counts()
)

print(
    "\nSaved to:",
    OUTPUT_FILE
)