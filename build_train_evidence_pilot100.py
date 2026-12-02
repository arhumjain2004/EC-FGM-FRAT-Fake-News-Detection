from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer


TRAIN_PATH = Path("data/processed/splits/train.csv")
INDEX_PATH = Path(
    "data/processed/evidence_index/multifc/multifc_evidence.faiss"
)
METADATA_PATH = Path(
    "data/processed/evidence_index/multifc/multifc_evidence_metadata.csv"
)
OUTPUT_PATH = Path(
    "data/processed/evidence/train_evidence_pilot100.csv"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PILOT_SIZE = 100
TOP_K = 3


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for path in (TRAIN_PATH, INDEX_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading training data...")
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig").fillna("")

    required_train = {"id", "label", "text"}
    missing = required_train - set(train.columns)
    if missing:
        raise ValueError(
            "Training CSV is missing columns: "
            + ", ".join(sorted(missing))
        )

    train = train[train["text"].astype(str).str.strip().ne("")].copy()
    if len(train) < PILOT_SIZE:
        raise ValueError(
            f"Only {len(train)} usable training rows available; "
            f"need {PILOT_SIZE}."
        )

    # Fixed seed makes the pilot reproducible.
    pilot = train.sample(n=PILOT_SIZE, random_state=42).reset_index(drop=True)

    print("Loading MultiFC FAISS index and metadata...")
    index = faiss.read_index(str(INDEX_PATH))
    metadata = pd.read_csv(METADATA_PATH, encoding="utf-8-sig").fillna("")

    required_metadata = {"ref_id", "evidence_id", "text"}
    missing = required_metadata - set(metadata.columns)
    if missing:
        raise ValueError(
            "Evidence metadata is missing columns: "
            + ", ".join(sorted(missing))
        )

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Index vectors ({index.ntotal}) != metadata rows "
            f"({len(metadata)})"
        )

    print(f"Pilot articles: {len(pilot)}")
    print(f"Evidence index vectors: {index.ntotal:,}")

    print("Loading sentence-transformer model...")
    model = SentenceTransformer(MODEL_NAME)

    # We encode article text as retrieval queries. The article label is
    # retained only as the supervised target and is NEVER used for retrieval.
    texts = pilot["text"].astype(str).tolist()

    print("Encoding pilot articles...")
    vectors = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    print("Searching evidence index...")
    scores, indices = index.search(vectors, index.ntotal)

    rows = []

    for article_pos, (_, article) in enumerate(pilot.iterrows()):
        seen_refs = set()
        rank = 0

        for score, idx in zip(scores[article_pos], indices[article_pos]):
            if idx < 0:
                continue

            passage = metadata.iloc[int(idx)]
            ref_id = str(passage["ref_id"]).strip()
            evidence_id = str(passage["evidence_id"]).strip()

            if not ref_id or ref_id in seen_refs:
                continue

            seen_refs.add(ref_id)
            rank += 1

            rows.append(
                {
                    "article_id": article["id"],
                    "label": article["label"],
                    "domain": article["domain"],
                    "dataset": article["dataset"],
                    "extraction_status": article["extraction_status"],
                    "evidence_rank": rank,
                    "evidence_ref_id": ref_id,
                    "evidence_id": evidence_id,
                    "similarity": round(float(score), 4),
                    "evidence_text": passage["text"],
                }
            )

            if rank >= TOP_K:
                break

    result_columns = [
        "article_id",
        "label",
        "domain",
        "dataset",
        "extraction_status",
        "evidence_rank",
        "evidence_ref_id",
        "evidence_id",
        "similarity",
        "evidence_text",
    ]

    result = pd.DataFrame(rows, columns=result_columns)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nSaved {len(result)} evidence rows to:")
    print(OUTPUT_PATH)
    print(
        f"Expected approximately {PILOT_SIZE * TOP_K} rows "
        f"({PILOT_SIZE} articles x {TOP_K} evidence passages)."
    )
    print("\nArticles represented:", result["article_id"].nunique())
    print("Distinct evidence claims:", result["evidence_ref_id"].nunique())
    print(
        "Similarity range:",
        round(result["similarity"].min(), 4),
        "to",
        round(result["similarity"].max(), 4),
    )

    print(
        "\nImportant: this is a retrieval pilot. The MultiFC evidence text "
        "has not been verified as true/false for these FakeNewsNet articles, "
        "and MultiFC verdict labels were not used."
    )


if __name__ == "__main__":
    main()
