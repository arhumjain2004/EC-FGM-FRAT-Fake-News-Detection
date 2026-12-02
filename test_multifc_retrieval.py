from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer


# Run from the project root: D:\EC-FGM-FRAT
INDEX_PATH = Path(
    "data/processed/evidence_index/multifc/multifc_evidence.faiss"
)
METADATA_PATH = Path(
    "data/processed/evidence_index/multifc/"
    "multifc_evidence_metadata.csv"
)

# Keep this separate from the original exploratory retrieval output.
OUTPUT_PATH = Path("results/multifc_retrieval_top5_leakage_filtered.csv")
EXCLUSION_LOG_PATH = Path("results/multifc_retrieval_exclusions.csv")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

claims = [
    {
        "claim_id": "claim_001",
        "claim": "Paul Ryan's plan includes 700 billion dollars in Medicare cuts",
    },
    {
        "claim_id": "claim_002",
        "claim": "The U.S. Senate health care bill reduces Medicare costs",
    },
    {
        "claim_id": "claim_003",
        "claim": "Warren Buffett says the super-rich pay lower tax rates than other taxpayers",
    },
    {
        "claim_id": "claim_004",
        "claim": "Marco Rubio says Ted Cruz voted for defense cuts",
    },
    {
        "claim_id": "claim_005",
        "claim": (
            "Barack Obama says Mitt Romney refused to say whether he "
            "supported the Lilly Ledbetter bill"
        ),
    },
]

# Provisional same-claim candidates identified by text matching.
# Verify these against the original MultiFC claim text before treating
# the exclusions as definitive. Do not use MultiFC verdict labels.
EXCLUDE_REF_IDS = {
    "claim_001": {"pomt-04831", "pomt-04684"},
    "claim_002": set(),
    "claim_003": {
        "pomt-01115",
        "pomt-10776",
        "pomt-06777",
        "pomt-13247"
    },
    "claim_004": {"pomt-14724", "pomt-01323"},
    "claim_005": {"pomt-04407", "pomt-05375"}
}


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading MultiFC index and metadata...")
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {INDEX_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {METADATA_PATH}")

    index = faiss.read_index(str(INDEX_PATH))
    metadata = pd.read_csv(METADATA_PATH).fillna("")

    required_columns = {"ref_id", "evidence_id", "text"}
    missing_columns = required_columns - set(metadata.columns)
    if missing_columns:
        raise ValueError(
            "Metadata is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Index vectors ({index.ntotal}) != metadata rows ({len(metadata)})"
        )

    print(f"Index vectors: {index.ntotal:,}")
    model = SentenceTransformer(MODEL_NAME)

    rows = []
    exclusion_rows = []

    for item in claims:
        query_id = item["claim_id"]
        excluded_refs = EXCLUDE_REF_IDS.get(query_id, set())

        vector = model.encode(
            [item["claim"]],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        # Search the complete index so filtering does not reduce the
        # candidate pool before same-claim references are excluded.
        scores, indices = index.search(vector, index.ntotal)

        seen_refs = set()
        rank = 0
        excluded_found = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            passage = metadata.iloc[int(idx)]
            ref_id = str(passage["ref_id"]).strip()

            if not ref_id:
                continue

            # Exclude all evidence passages attached to a provisionally
            # matched source claim, not just one passage from that claim.
            if ref_id in excluded_refs:
                if ref_id not in excluded_found:
                    exclusion_rows.append(
                        {
                            "query_id": query_id,
                            "query_claim": item["claim"],
                            "excluded_ref_id": ref_id,
                            "similarity_of_best_excluded_passage": round(
                                float(score), 4
                            ),
                            "reason": (
                                "Provisional same-claim match; manually "
                                "verify before formal reporting."
                            ),
                        }
                    )
                    excluded_found.add(ref_id)
                continue

            # Retain only the highest-ranked passage per distinct
            # MultiFC claim reference.
            if ref_id in seen_refs:
                continue

            seen_refs.add(ref_id)
            rank += 1

            rows.append(
                {
                    "query_id": query_id,
                    "query_claim": item["claim"],
                    "rank": rank,
                    "matched_ref_id": ref_id,
                    "similarity": round(float(score), 4),
                    "evidence_id": passage["evidence_id"],
                    "passage": passage["text"],
                }
            )

            if rank >= TOP_K:
                break

        print(
            f"{query_id}: retrieved {rank} distinct references "
            f"after provisional exclusions "
            f"({len(excluded_found)} excluded reference(s) encountered)"
        )
        if rank < TOP_K:
            print(
                f"  Note: only {rank} eligible references were found; "
                f"the output will contain fewer than {TOP_K} for this query."
            )

    result = pd.DataFrame(
        rows,
        columns=[
            "query_id",
            "query_claim",
            "rank",
            "matched_ref_id",
            "similarity",
            "evidence_id",
            "passage",
        ],
    )
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    exclusions = pd.DataFrame(
        exclusion_rows,
        columns=[
            "query_id",
            "query_claim",
            "excluded_ref_id",
            "similarity_of_best_excluded_passage",
            "reason",
        ],
    )
    exclusions.to_csv(EXCLUSION_LOG_PATH, index=False, encoding="utf-8-sig")

    print(f"\nSaved {len(result)} eligible results to: {OUTPUT_PATH}")
    print(
        f"Saved {len(exclusions)} encountered exclusions to: "
        f"{EXCLUSION_LOG_PATH}"
    )
    print("\nEligible top results:")
    for _, row in result.iterrows():
        print(
            f"\n{row['query_id']} | rank {row['rank']} "
            f"| score {row['similarity']} "
            f"| ref_id {row['matched_ref_id']}"
        )
        print(f"Query: {row['query_claim']}")
        print(f"Passage: {str(row['passage'])[:600]}")

    print(
        "\nReminder: exclusions are provisional text-match candidates. "
        "Manually verify them before describing the evaluation as "
        "leakage-controlled."
    )


if __name__ == "__main__":
    main()
