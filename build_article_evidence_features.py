from pathlib import Path
import numpy as np
import pandas as pd


BASE = Path("data/processed")

EVIDENCE_DIR = BASE / "evidence"
EMBED_DIR = BASE / "evidence_embeddings"
OUTPUT_DIR = BASE / "evidence_article_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = -4.0

CONFIDENCE_COLUMNS = [
    "best_reranker",
    "best_faiss",
    "mean_reranker",
    "passages_above_m4",
    "score_gap",
]


def build_split(split_name):
    evidence_path = EVIDENCE_DIR / f"{split_name}_evidence_reranked.csv"
    embedding_path = EMBED_DIR / f"{split_name}_embeddings.npy"

    print(f"\nProcessing {split_name}...")
    print(f"Evidence CSV: {evidence_path}")
    print(f"Embeddings:   {embedding_path}")

    df = pd.read_csv(evidence_path)
    embeddings = np.load(embedding_path)

    if len(df) != len(embeddings):
        raise ValueError(
            f"{split_name}: CSV rows ({len(df)}) != "
            f"embedding rows ({len(embeddings)})"
        )

    required = [
        "article_id",
        "final_rank",
        "faiss_similarity",
        "reranker_score",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{split_name}: missing columns {missing}")

    if embeddings.ndim != 2 or embeddings.shape[1] != 384:
        raise ValueError(
            f"{split_name}: expected embeddings shape (N, 384), "
            f"got {embeddings.shape}"
        )

    evidence_vectors = []
    confidence_rows = []
    article_ids = []
    labels = []

    # CSV order and embedding order are identical by construction.
    df = df.reset_index(drop=True)

    for article_id, group in df.groupby("article_id", sort=False):
        row_indices = group.index.to_numpy()

        article_embeddings = embeddings[row_indices]

        # Candidates passing the retrieval-confidence gate.
        keep = group["reranker_score"].to_numpy() >= THRESHOLD

        kept_indices = row_indices[keep]
        kept_group = group.iloc[np.where(keep)[0]]

        # ---------------------------------------------------------
        # Evidence representation
        # ---------------------------------------------------------
        if len(kept_indices) == 0:
            # Explicit no-evidence state.
            evidence_vector = np.zeros(384, dtype=np.float32)
        else:
            kept_embeddings = embeddings[kept_indices]

            scores = kept_group["reranker_score"].to_numpy(dtype=np.float32)

            # Stable softmax over retained evidence scores.
            scores_shifted = scores - scores.max()
            weights = np.exp(scores_shifted)
            weights = weights / weights.sum()

            evidence_vector = np.sum(
                kept_embeddings * weights[:, None],
                axis=0,
            ).astype(np.float32)

            # Re-normalize the aggregated evidence vector.
            norm = np.linalg.norm(evidence_vector)

            if norm > 0:
                evidence_vector /= norm

        # ---------------------------------------------------------
        # Confidence features
        # ---------------------------------------------------------
        reranker_scores = group["reranker_score"].to_numpy(dtype=np.float32)
        faiss_scores = group["faiss_similarity"].to_numpy(dtype=np.float32)

        best_reranker = float(reranker_scores.max())
        best_faiss = float(faiss_scores.max())
        mean_reranker = float(reranker_scores.mean())

        passages_above_m4 = int((reranker_scores >= THRESHOLD).sum())

        sorted_scores = np.sort(reranker_scores)[::-1]

        if len(sorted_scores) >= 2:
            score_gap = float(sorted_scores[0] - sorted_scores[1])
        else:
            score_gap = 0.0

        confidence_rows.append([
            best_reranker,
            best_faiss,
            mean_reranker,
            passages_above_m4,
            score_gap,
        ])

        evidence_vectors.append(evidence_vector)
        article_ids.append(article_id)

        if "label" in group.columns:
            labels.append(int(group["label"].iloc[0]))

    evidence_vectors = np.stack(evidence_vectors).astype(np.float32)
    confidence_features = np.asarray(
        confidence_rows,
        dtype=np.float32,
    )

    # -------------------------------------------------------------
    # Safety checks
    # -------------------------------------------------------------
    if not np.isfinite(evidence_vectors).all():
        raise ValueError(f"{split_name}: non-finite evidence values found")

    if not np.isfinite(confidence_features).all():
        raise ValueError(f"{split_name}: non-finite confidence values found")

    if len(article_ids) != len(set(article_ids)):
        raise ValueError(f"{split_name}: duplicate article IDs found")

    # -------------------------------------------------------------
    # Save
    # -------------------------------------------------------------
    np.save(
        OUTPUT_DIR / f"{split_name}_evidence_vectors.npy",
        evidence_vectors,
    )

    np.save(
        OUTPUT_DIR / f"{split_name}_confidence_raw.npy",
        confidence_features,
    )

    manifest = pd.DataFrame({
        "article_id": article_ids,
        "label": labels,
    })

    manifest.to_csv(
        OUTPUT_DIR / f"{split_name}_manifest.csv",
        index=False,
    )

    print(f"Articles:             {len(article_ids)}")
    print(f"Evidence vectors:     {evidence_vectors.shape}")
    print(f"Confidence features:  {confidence_features.shape}")
    print(
        f"Evidence available:  "
        f"{(confidence_features[:, 3] > 0).sum()} / "
        f"{len(confidence_features)} "
        f"({100 * (confidence_features[:, 3] > 0).mean():.2f}%)"
    )
    print(
        f"No evidence:         "
        f"{(confidence_features[:, 3] == 0).sum()}"
    )

    return evidence_vectors, confidence_features


if __name__ == "__main__":
    train_vectors, train_conf = build_split("train")
    val_vectors, val_conf = build_split("validation")

    print("\n" + "=" * 60)
    print("EVIDENCE ARTICLE FEATURES COMPLETE")
    print("=" * 60)

    print("Train evidence:", train_vectors.shape)
    print("Val evidence:  ", val_vectors.shape)
    print("Train conf:    ", train_conf.shape)
    print("Val conf:      ", val_conf.shape)

    print("\nExpected:")
    print("Train evidence: (12424, 384)")
    print("Val evidence:   (1553, 384)")
    print("Train conf:     (12424, 5)")
    print("Val conf:       (1553, 5)")
