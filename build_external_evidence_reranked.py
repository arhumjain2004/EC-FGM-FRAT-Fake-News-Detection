
from pathlib import Path

import faiss
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder


ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "results" / "external_fusion_eval"
OUTPUT_DIR = INPUT_DIR / "evidence"

INDEX_PATH = (
    ROOT / "data" / "processed" / "evidence_index"
    / "multifc" / "multifc_evidence.faiss"
)
METADATA_PATH = (
    ROOT / "data" / "processed" / "evidence_index"
    / "multifc" / "multifc_evidence_metadata.csv"
)

EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_K = 20
FINAL_K = 3
BATCH_SIZE = 8

DATASET_NAME = "buzzfeed"
OUTPUT_NAME = "buzzfeed_full_evidence_reranked.csv"


def process_dataset(name, index, metadata, embedder, reranker):
    input_path = INPUT_DIR / f"{name}_articles.csv"

    # Use a separate output filename; preserve the existing pilot CSV.
    if name != DATASET_NAME:
        raise ValueError(
            f"This script is restricted to {DATASET_NAME!r}; got {name!r}"
        )

    output_path = OUTPUT_DIR / OUTPUT_NAME

    if not input_path.exists():
        raise FileNotFoundError(f"Missing article file: {input_path}")

    print(f"\n=== Retrieving evidence for {name} ===")
    df = pd.read_csv(input_path, encoding="utf-8-sig").fillna("")

    required = {"external_id", "text", "label", "dataset", "domain"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")

    # Keep all nonblank articles; do not apply the old 100-article limit.
    df = df[df["text"].astype(str).str.strip().ne("")].copy()
    df["external_id"] = df["external_id"].astype(str)

    if df["external_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate article IDs")

    if df.empty:
        raise ValueError(f"{name}: no articles with nonblank text")

    expected_ids = set(df["external_id"])
    print(f"Articles to process: {len(df):,}")
    print(f"Expected evidence passages: up to {len(df) * FINAL_K:,}")

    rows = []
    texts = df["text"].astype(str).tolist()

    # Encode and retrieve in small batches to limit memory use.
    for start in range(0, len(df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(df))
        batch_df = df.iloc[start:end]
        batch_texts = texts[start:end]

        vectors = embedder.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        scores, indices = index.search(vectors, RETRIEVAL_K)

        for pos, (_, article) in enumerate(batch_df.iterrows()):
            candidates = []
            seen_refs = set()

            for rank, (score, idx) in enumerate(
                zip(scores[pos], indices[pos]), start=1
            ):
                if idx < 0:
                    continue

                passage = metadata.iloc[int(idx)]
                ref_id = str(passage["ref_id"]).strip()

                if not ref_id or ref_id in seen_refs:
                    continue

                seen_refs.add(ref_id)

                candidates.append({
                    "retrieval_rank": rank,
                    "faiss_similarity": float(score),
                    "evidence_ref_id": ref_id,
                    "evidence_id": str(passage["evidence_id"]),
                    "evidence_text": str(passage["text"]),
                })

            if not candidates:
                continue

            pairs = [
                (str(article["text"]), c["evidence_text"])
                for c in candidates
            ]

            rerank_scores = reranker.predict(
                pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
            )

            for candidate, score in zip(candidates, rerank_scores):
                candidate["reranker_score"] = float(score)

            candidates.sort(
                key=lambda c: c["reranker_score"],
                reverse=True,
            )

            for final_rank, candidate in enumerate(
                candidates[:FINAL_K], start=1
            ):
                rows.append({
                    "article_id": article["external_id"],
                    "label": int(article["label"]),
                    "domain": article["domain"],
                    "dataset": article["dataset"],
                    "final_rank": final_rank,
                    "retrieval_rank": candidate["retrieval_rank"],
                    "evidence_ref_id": candidate["evidence_ref_id"],
                    "evidence_id": candidate["evidence_id"],
                    "faiss_similarity": round(
                        candidate["faiss_similarity"], 4
                    ),
                    "reranker_score": round(
                        candidate["reranker_score"], 4
                    ),
                    "evidence_text": candidate["evidence_text"],
                })

        print(
            f"Processed {end:,}/{len(df):,} articles",
            flush=True,
        )

    columns = [
        "article_id", "label", "domain", "dataset", "final_rank",
        "retrieval_rank", "evidence_ref_id", "evidence_id",
        "faiss_similarity", "reranker_score", "evidence_text",
    ]
    result = pd.DataFrame(rows, columns=columns)

    if result.empty:
        raise RuntimeError(f"{name}: no evidence rows were generated")

    represented_ids = set(result["article_id"].astype(str))
    missing_ids = expected_ids - represented_ids

    if missing_ids:
        examples = sorted(missing_ids)[:10]
        raise RuntimeError(
            f"{len(missing_ids)} articles have no retrieved passages. "
            f"Examples: {examples}. Output was not saved."
        )

    if not represented_ids.issubset(expected_ids):
        raise RuntimeError("Output contains IDs not present in the input")

    counts = result.groupby("article_id").size()
    print(f"Articles represented: {len(represented_ids):,}")
    print(f"Evidence rows: {len(result):,}")
    print("Passages per article:")
    print(counts.value_counts().sort_index().to_string())

    # Write to the full-run filename, never the pilot filename.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved evidence rows: {len(result):,}")
    print(f"Output: {output_path}")
    print(
        "Reminder: retrieved passages are candidates, not verified "
        "supporting or refuting evidence."
    )


def main():
    for path in (INDEX_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    input_path = INPUT_DIR / f"{DATASET_NAME}_articles.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Required article file not found: {input_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading FAISS index and evidence metadata...")
    index = faiss.read_index(str(INDEX_PATH))
    metadata = pd.read_csv(
        METADATA_PATH, encoding="utf-8-sig"
    ).fillna("")

    required_meta = {"ref_id", "evidence_id", "text"}
    missing = required_meta - set(metadata.columns)
    if missing:
        raise ValueError(
            f"Evidence metadata missing columns: {sorted(missing)}"
        )

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Index vectors ({index.ntotal}) != metadata rows "
            f"({len(metadata)})"
        )

    print(f"Evidence passages: {index.ntotal:,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model device: {device}")

    embedder = SentenceTransformer(
        EMBEDDER_NAME,
        device=device,
    )
    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512,
        device=device,
    )

    # Full BuzzFeed dataset only. WELFake is not processed.
    process_dataset(
        DATASET_NAME,
        index,
        metadata,
        embedder,
        reranker,
    )


if __name__ == "__main__":
    main()
