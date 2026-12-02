import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

META_PATH = (
    "data/processed/evidence_index/passages/"
    "factcheck_passages.csv"
)
INDEX_PATH = (
    "data/processed/evidence_index/passages/"
    "factcheck_passages.faiss"
)

df = pd.read_csv(META_PATH).fillna("")
index = faiss.read_index(INDEX_PATH)
model = SentenceTransformer("all-MiniLM-L6-v2")

query = "Paul Ryan's plan includes 700 billion dollars in Medicare cuts"
exclude_id = "politifact6646"

query_vector = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

# Search every passage, then exclude the source article.
scores, ids = index.search(query_vector, index.ntotal)

results = []
seen_articles = set()

for score, idx in zip(scores[0], ids[0]):
    row = df.iloc[int(idx)]
    article_id = str(row["article_id"]).strip()

    if article_id == exclude_id:
        continue

    if article_id in seen_articles:
        continue

    seen_articles.add(article_id)
    results.append({
        "article_id": article_id,
        "paragraph_no": row["paragraph_no"],
        "score": float(score),
        "url": row["news_url"],
        "passage": row["passage"],
    })

print("Query:", query)
print("Excluded article:", exclude_id)
print("Distinct alternative articles:", len(results))
print("\nTop 5 alternative article passages:")

for rank, result in enumerate(results[:5], start=1):
    print(f"\n{rank}. Article: {result['article_id']}")
    print(f"   Paragraph: {result['paragraph_no']}")
    print(f"   Similarity: {result['score']:.4f}")
    print(f"   URL: {result['url']}")
    print(f"   Passage: {result['passage'][:500]}")