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
EXPANSION_PATH = Path(
    "data/processed/evidence/multifc_query_expansion_pilot.csv"
)

OUTPUT_PATH = Path("results/multifc_query_expansion_top5.csv")
EXCLUSION_LOG_PATH = Path("results/multifc_query_expansion_exclusions.csv")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

# Keep these aligned with the provisional exclusions in your existing
# test_multifc_retrieval.py. Verify the matches manually before formal reporting.
EXCLUDE_REF_IDS = {
    "claim_001": {"pomt-04831", "pomt-04684"},
    "claim_002": set(),
    "claim_003": {
        "pomt-01115",
        "pomt-10776",
        "pomt-06777",
        "pomt-13247",
    },
    "claim_004": {"pomt-14724", "pomt-01323"},
    "claim_005": {"pomt-04407", "pomt-05375"},
}


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for path in (INDEX_PATH, METADATA_PATH, EXPANSION_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading expansion queries, MultiFC index, and metadata...")
    queries = pd.read_csv(EXPANSION_PATH, encoding="utf-8-sig").fillna("")
    required_query_columns = {
        "query_id", "original_query", "query_variant", "purpose"
    }
    missing_query_columns = required_query_columns - set(queries.columns)
    if missing_query_columns:
        raise ValueError(
            "Expansion CSV is missing columns: "
            + ", ".join(sorted(missing_query_columns))
        )

    queries = queries[
        queries["query_id"].astype(str).str.strip().ne("")
        & queries["query_variant"].astype(str).str.strip().ne("")
    ].copy()
    if queries.empty:
        raise ValueError("No usable query variants found in expansion CSV.")

    index = faiss.read_index(str(INDEX_PATH))
    metadata = pd.read_csv(METADATA_PATH, encoding="utf-8-sig").fillna("")
    required_metadata_columns = {"ref_id", "evidence_id", "text"}
    missing_metadata_columns = required_metadata_columns - set(metadata.columns)
    if missing_metadata_columns:
        raise ValueError(
            "Metadata is missing columns: "
            + ", ".join(sorted(missing_metadata_columns))
        )
    if index.ntotal != len(metadata):
        raise ValueError(
            f"Index vectors ({index.ntotal}) != metadata rows ({len(metadata)})"
        )

    print(f"Query variants: {len(queries)}")
    print(f"Index vectors: {index.ntotal:,}")
    model = SentenceTransformer(MODEL_NAME)

    # Search each variant against the full index, apply the original-claim
    # exclusions, and aggregate candidates by claim and distinct ref_id.
    best_by_claim_ref = {}
    exclusion_rows = []

    for query_number, (_, query_row) in enumerate(queries.iterrows(), start=1):
        query_id = str(query_row["query_id"]).strip()
        original_query = str(query_row["original_query"]).strip()
        query_variant = str(query_row["query_variant"]).strip()
        purpose = str(query_row["purpose"]).strip()
        excluded_refs = EXCLUDE_REF_IDS.get(query_id, set())

        vector = model.encode(
            [query_variant],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        scores, indices = index.search(vector, index.ntotal)

        seen_refs_for_variant = set()
        excluded_found = set()
        eligible_count = 0

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            passage = metadata.iloc[int(idx)]
            ref_id = str(passage["ref_id"]).strip()
            if not ref_id:
                continue

            if ref_id in excluded_refs:
                if ref_id not in excluded_found:
                    exclusion_rows.append(
                        {
                            "query_id": query_id,
                            "query_variant": query_variant,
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

            # Each query variant contributes at most one passage per source
            # claim. Across variants, retain the highest-scoring passage.
            if ref_id in seen_refs_for_variant:
                continue
            seen_refs_for_variant.add(ref_id)
            eligible_count += 1

            key = (query_id, ref_id)
            candidate = {
                "query_id": query_id,
                "original_query": original_query,
                "matched_ref_id": ref_id,
                "similarity": float(score),
                "evidence_id": passage["evidence_id"],
                "passage": passage["text"],
                "matched_query_variant": query_variant,
                "variant_purpose": purpose,
            }
            if (
                key not in best_by_claim_ref
                or candidate["similarity"] > best_by_claim_ref[key]["similarity"]
            ):
                best_by_claim_ref[key] = candidate

        print(
            f"[{query_number}/{len(queries)}] {query_id}: searched variant; "
            f"{eligible_count} eligible distinct references scanned; "
            f"{len(excluded_found)} provisional exclusion(s) encountered."
        )

    # Rank the aggregated candidates per original claim and retain top five.
    grouped = {}
    for (query_id, _), candidate in best_by_claim_ref.items():
        grouped.setdefault(query_id, []).append(candidate)

    output_rows = []
    for query_id, candidates in grouped.items():
        candidates.sort(key=lambda row: row["similarity"], reverse=True)
        for rank, candidate in enumerate(candidates[:TOP_K], start=1):
            row = dict(candidate)
            row["rank"] = rank
            row["similarity"] = round(row["similarity"], 4)
            output_rows.append(row)

    result_columns = [
        "query_id",
        "original_query",
        "rank",
        "matched_ref_id",
        "similarity",
        "evidence_id",
        "passage",
        "matched_query_variant",
        "variant_purpose",
    ]
    result = pd.DataFrame(output_rows, columns=result_columns)
    result = result.sort_values(["query_id", "rank"])
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    exclusions = pd.DataFrame(
        exclusion_rows,
        columns=[
            "query_id",
            "query_variant",
            "excluded_ref_id",
            "similarity_of_best_excluded_passage",
            "reason",
        ],
    ).drop_duplicates(
        subset=["query_id", "query_variant", "excluded_ref_id"]
    )
    exclusions.to_csv(EXCLUSION_LOG_PATH, index=False, encoding="utf-8-sig")

    print(f"\nSaved {len(result)} aggregated top results to: {OUTPUT_PATH}")
    print(
        f"Saved {len(exclusions)} exclusion observations to: "
        f"{EXCLUSION_LOG_PATH}"
    )
    print("\nExpanded-query top results:")
    for _, row in result.iterrows():
        print(
            f"\n{row['query_id']} | rank {row['rank']} "
            f"| score {row['similarity']} "
            f"| ref_id {row['matched_ref_id']}"
        )
        print(f"Variant: {row['matched_query_variant']}")
        print(f"Passage: {str(row['passage'])[:500]}")

    print(
        "\nReminder: results are retrieval candidates, not verified evidence. "
        "Exclusions are provisional and must be manually checked."
    )


if __name__ == "__main__":
    main()
