
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from pathlib import Path

# Existing pilot passage index
INDEX_PATH = Path("data/processed/evidence_index/passages/factcheck_passages.faiss")
METADATA_PATH = Path("data/processed/evidence_index/passages/factcheck_passages.csv")
OUTPUT_PATH = Path("results/evidence_retrieval_eval.csv")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

# Pilot claims: query text and originating article to exclude
claims = [
    {
        "claim_id": "claim_001",
        "claim": "Paul Ryan's plan includes 700 billion dollars in Medicare cuts",
        "source_article_id": "politifact6646",
    },
    {
        "claim_id": "claim_002",
        "claim": "The U.S. Senate health care bill reduces Medicare costs",
        "source_article_id": "politifact4275",
    },
    {
        "claim_id": "claim_003",
        "claim": "Warren Buffett says the super-rich pay lower tax rates than other taxpayers",
        "source_article_id": "politifact13283",
    },
    {
        "claim_id": "claim_004",
        "claim": "Marco Rubio says Ted Cruz voted for defense cuts",
        "source_article_id": "politifact11761",
    },
    {
        "claim_id": "claim_005",
        "claim": "Barack Obama says Mitt Romney refused to say whether he supported the Lilly Ledbetter bill",
        "source_article_id": "politifact6939",
    },
]

def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    index = faiss.read_index(str(INDEX_PATH))
    metadata = pd.read_csv(METADATA_PATH).fillna("")

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Index has {index.ntotal} vectors but metadata has {len(metadata)} rows."
        )

    model = SentenceTransformer(MODEL_NAME)
    rows = []

    for item in claims:
        query_vector = model.encode(
            [item["claim"]],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        # Search all passages so source exclusion doesn't hide valid alternatives
        scores, indices = index.search(query_vector, index.ntotal)

        found = 0
        seen_articles = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            passage = metadata.iloc[int(idx)]
            article_id = str(passage["article_id"])

            if article_id == item["source_article_id"]:
                continue
            if article_id in seen_articles:
                continue

            seen_articles.add(article_id)
            found += 1

            rows.append({
                "claim_id": item["claim_id"],
                "claim": item["claim"],
                "excluded_source_article_id": item["source_article_id"],
                "rank": found,
                "retrieved_article_id": article_id,
                "similarity": round(float(score), 4),
                "paragraph_no": passage["paragraph_no"],
                "url": passage["news_url"],
                "passage": passage["passage"],
                "relevance_label": "",
                "review_notes": "",
            })

            if found >= TOP_K:
                break

        print(f"{item['claim_id']}: retrieved {found} distinct alternative articles")

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nSaved {len(results)} retrieval results to: {OUTPUT_PATH}")
    print("Fill in relevance_label manually:")
    print("Relevant | Topically related | Irrelevant | Unclear")

if __name__ == "__main__":
    main()