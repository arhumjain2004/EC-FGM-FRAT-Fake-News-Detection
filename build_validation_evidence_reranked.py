from pathlib import Path

import faiss
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder


SPLIT_PATH = Path("data/processed/splits/validation.csv")
INDEX_PATH = Path(
    "data/processed/evidence_index/multifc/multifc_evidence.faiss"
)
METADATA_PATH = Path(
    "data/processed/evidence_index/multifc/multifc_evidence_metadata.csv"
)
OUTPUT_PATH = Path(
    "data/processed/evidence/validation_evidence_reranked.csv"
)

EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_K = 20
FINAL_K = 3
BATCH_SIZE = 16


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for path in (SPLIT_PATH, INDEX_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading validation data...")
    df = pd.read_csv(SPLIT_PATH, encoding="utf-8-sig").fillna("")

    required = {"id", "label", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Validation CSV is missing columns: "
            + ", ".join(sorted(missing))
        )

    df = df[df["text"].astype(str).str.strip().ne("")].copy()
    df["id"] = df["id"].astype(str)

    if df["id"].duplicated().any():
        raise ValueError("Duplicate validation article IDs found.")

    print(f"Validation articles: {len(df)}")

    print("Loading FAISS index and metadata...")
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
            f"Index vectors ({index.ntotal}) != metadata rows ({len(metadata)})"
        )

    print(f"Evidence index vectors: {index.ntotal:,}")

    print("\nLoading MiniLM retriever...")
    embedder = SentenceTransformer(EMBEDDER_NAME)

    texts = df["text"].astype(str).tolist()

    print("Encoding validation articles...")
    vectors = embedder.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    print(f"Retrieving top {RETRIEVAL_K} candidates per article...")
    scores, indices = index.search(vectors, RETRIEVAL_K)

    print("\nLoading CrossEncoder reranker...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Reranker device: {device}")

    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512,
        device=device,
    )

    rows = []

    for article_pos, (_, article) in enumerate(df.iterrows()):
        article_text = str(article["text"])

        candidates = []
        seen_refs = set()

        for retrieval_rank, (score, idx) in enumerate(
            zip(scores[article_pos], indices[article_pos]), start=1
        ):
            if idx < 0:
                continue

            passage = metadata.iloc[int(idx)]
            ref_id = str(passage["ref_id"]).strip()

            if not ref_id or ref_id in seen_refs:
                continue

            seen_refs.add(ref_id)

            candidates.append(
                {
                    "retrieval_rank": retrieval_rank,
                    "faiss_similarity": float(score),
                    "evidence_ref_id": ref_id,
                    "evidence_id": str(passage["evidence_id"]),
                    "evidence_text": str(passage["text"]),
                }
            )

        if not candidates:
            continue

        pairs = [
            (article_text, candidate["evidence_text"])
            for candidate in candidates
        ]

        rerank_scores = reranker.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )

        for candidate, rerank_score in zip(candidates, rerank_scores):
            candidate["reranker_score"] = float(rerank_score)

        candidates.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )

        for final_rank, candidate in enumerate(
            candidates[:FINAL_K], start=1
        ):
            rows.append(
                {
                    "article_id": article["id"],
                    "label": article["label"],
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
                }
            )

        if (article_pos + 1) % 100 == 0:
            print(
                f"Processed {article_pos + 1}/{len(df)} validation articles",
                flush=True,
            )

    columns = [
        "article_id",
        "label",
        "domain",
        "dataset",
        "final_rank",
        "retrieval_rank",
        "evidence_ref_id",
        "evidence_id",
        "faiss_similarity",
        "reranker_score",
        "evidence_text",
    ]

    result = pd.DataFrame(rows, columns=columns)

    if result.empty:
        raise RuntimeError("No evidence rows were generated.")

    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n========================================")
    print("VALIDATION EVIDENCE RETRIEVAL COMPLETE")
    print("========================================")
    print(f"Saved rows: {len(result)}")
    print(f"Articles represented: {result['article_id'].nunique()}")
    print(f"Output: {OUTPUT_PATH}")
    print(
        f"Expected up to {len(df) * FINAL_K} rows "
        f"({len(df)} articles x {FINAL_K} passages)."
    )

    print("\nFinal-rank reranker summary:")
    print(
        result.groupby("final_rank")["reranker_score"]
        .agg(["count", "mean", "min", "max"])
        .round(4)
    )

    print(
        "\nImportant: retrieved passages are candidate evidence only. "
        "No MultiFC verdict labels were used, and retrieval does not "
        "establish that a passage is true, false, supporting, or refuting."
    )


if __name__ == "__main__":
    main()
