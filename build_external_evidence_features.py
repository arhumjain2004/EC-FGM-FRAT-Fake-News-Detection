
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "results" / "external_fusion_eval"
EVIDENCE_DIR = BASE_DIR / "evidence"
OUTPUT_DIR = BASE_DIR / "evidence_features"

EVIDENCE_FILE = EVIDENCE_DIR / "buzzfeed_full_evidence_reranked.csv"
ARTICLES_FILE = BASE_DIR / "buzzfeed_articles.csv"

EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = -4.0

CONFIDENCE_COLUMNS = [
    "best_reranker",
    "best_faiss",
    "mean_reranker",
    "passages_above_m4",
    "score_gap",
]


def main():
    if not EVIDENCE_FILE.exists():
        raise FileNotFoundError(f"Missing evidence CSV: {EVIDENCE_FILE}")
    if not ARTICLES_FILE.exists():
        raise FileNotFoundError(f"Missing articles CSV: {ARTICLES_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    evidence_df = pd.read_csv(
        EVIDENCE_FILE, encoding="utf-8-sig"
    ).fillna("")

    required = {
        "article_id", "label", "final_rank",
        "faiss_similarity", "reranker_score", "evidence_text",
    }
    missing = required - set(evidence_df.columns)
    if missing:
        raise ValueError(f"Missing evidence columns: {sorted(missing)}")

    evidence_df["article_id"] = evidence_df["article_id"].astype(str)
    evidence_df["reranker_score"] = pd.to_numeric(
        evidence_df["reranker_score"], errors="raise"
    )
    evidence_df["faiss_similarity"] = pd.to_numeric(
        evidence_df["faiss_similarity"], errors="raise"
    )
    evidence_df["final_rank"] = pd.to_numeric(
        evidence_df["final_rank"], errors="raise"
    )

    articles = pd.read_csv(ARTICLES_FILE, encoding="utf-8-sig").copy()
    if not {"external_id", "label"}.issubset(articles.columns):
        raise ValueError("Articles CSV must contain external_id and label.")

    articles["external_id"] = articles["external_id"].astype(str)

    if articles["external_id"].duplicated().any():
        raise ValueError("Duplicate IDs in articles CSV.")

    expected_ids = set(articles["external_id"])
    evidence_ids = set(evidence_df["article_id"])

    if evidence_ids != expected_ids:
        missing_ids = expected_ids - evidence_ids
        extra_ids = evidence_ids - expected_ids
        raise ValueError(
            f"Article ID mismatch. Missing: {len(missing_ids)}, "
            f"unexpected: {len(extra_ids)}"
        )

    counts = evidence_df.groupby("article_id").size()
    if not (counts == 3).all() or len(counts) != len(articles):
        raise ValueError("Expected exactly 3 evidence passages per article.")

    # Check each article's label agrees between the two CSVs.
    label_map = dict(zip(articles["external_id"], articles["label"].astype(int)))
    for article_id, group in evidence_df.groupby("article_id"):
        labels = set(pd.to_numeric(group["label"], errors="raise").astype(int))
        if labels != {label_map[article_id]}:
            raise ValueError(f"Label mismatch for article {article_id}")

    embedder = SentenceTransformer(EMBEDDER_NAME, device="cpu")

    evidence_vectors = []
    confidence_rows = []
    manifest_rows = []

    # Preserve the standardized article order.
    for i, (_, article) in enumerate(articles.iterrows(), start=1):
        article_id = str(article["external_id"])
        group = evidence_df[
            evidence_df["article_id"] == article_id
        ].sort_values("final_rank").reset_index(drop=True)

        passage_texts = group["evidence_text"].astype(str).tolist()
        if any(not text.strip() for text in passage_texts):
            raise ValueError(f"Blank evidence text for article {article_id}")

        embeddings = embedder.encode(
            passage_texts,
            batch_size=8,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        if embeddings.shape != (3, 384):
            raise ValueError(
                f"{article_id}: unexpected embedding shape {embeddings.shape}"
            )

        scores = group["reranker_score"].to_numpy(dtype=np.float32)
        faiss_scores = group["faiss_similarity"].to_numpy(dtype=np.float32)
        keep = scores >= THRESHOLD

        if not keep.any():
            vector = np.zeros(384, dtype=np.float32)
        else:
            kept_embeddings = embeddings[keep]
            kept_scores = scores[keep]
            weights = np.exp(kept_scores - kept_scores.max())
            weights /= weights.sum()
            vector = np.sum(
                kept_embeddings * weights[:, None], axis=0
            ).astype(np.float32)

            norm = np.linalg.norm(vector)
            if norm > 0:
                vector /= norm

        sorted_scores = np.sort(scores)[::-1]
        score_gap = float(sorted_scores[0] - sorted_scores[1])

        confidence_rows.append([
            float(scores.max()),
            float(faiss_scores.max()),
            float(scores.mean()),
            int(keep.sum()),
            score_gap,
        ])
        evidence_vectors.append(vector)
        manifest_rows.append({
            "article_id": article_id,
            "label": int(article["label"]),
        })

        if i % 100 == 0 or i == len(articles):
            print(f"Processed {i:,}/{len(articles):,} articles")

    evidence_array = np.stack(evidence_vectors).astype(np.float32)
    confidence_array = np.asarray(confidence_rows, dtype=np.float32)
    manifest = pd.DataFrame(manifest_rows, columns=["article_id", "label"])

    if evidence_array.shape != (len(articles), 384):
        raise ValueError(f"Unexpected evidence array shape: {evidence_array.shape}")
    if confidence_array.shape != (len(articles), 5):
        raise ValueError(
            f"Unexpected confidence feature shape: {confidence_array.shape}"
        )
    if not np.isfinite(evidence_array).all():
        raise ValueError("Non-finite evidence vector values.")
    if not np.isfinite(confidence_array).all():
        raise ValueError("Non-finite confidence feature values.")

    np.save(
        OUTPUT_DIR / "buzzfeed_full_evidence_vectors.npy",
        evidence_array,
    )
    np.save(
        OUTPUT_DIR / "buzzfeed_full_confidence_raw.npy",
        confidence_array,
    )
    manifest.to_csv(
        OUTPUT_DIR / "buzzfeed_full_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nFull BuzzFeed evidence feature generation complete.")
    print(f"Articles: {len(manifest):,}")
    print(f"Evidence vectors: {evidence_array.shape}")
    print(f"Confidence features: {confidence_array.shape}")
    print(
        "Articles with retained passages:",
        int((confidence_array[:, 3] > 0).sum()),
    )
    print("Output directory:", OUTPUT_DIR)
    print(
        "\nReminder: retrieved passages are candidates, "
        "not verified supporting/refuting evidence."
    )


if __name__ == "__main__":
    main()
