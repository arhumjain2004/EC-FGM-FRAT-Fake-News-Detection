import os
import re
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

CORPUS = "data/processed/evidence_index/factcheck_pilot_metadata.csv"
OUT_DIR = "data/processed/evidence_index/passages"
MODEL_NAME = "all-MiniLM-L6-v2"

os.makedirs(OUT_DIR, exist_ok=True)

print("Loading fact-check corpus...")
df = pd.read_csv(CORPUS).fillna("")

passages = []

for _, row in df.iterrows():
    article_id = str(row["id"]).strip()
    url = str(row["news_url"]).strip()
    text = str(row["text"]).strip()

    # Split on paragraph breaks, preserving article provenance.
    parts = re.split(r"\n\s*\n", text)

    # If extraction uses single newlines, split those too.
    if len(parts) <= 1:
        parts = text.splitlines()

    for paragraph_no, part in enumerate(parts, start=1):
        passage = re.sub(r"\s+", " ", part).strip()

        # Filter short fragments and retain source metadata.
        if len(passage) < 100:
            continue

        passages.append({
            "article_id": article_id,
            "paragraph_no": paragraph_no,
            "news_url": url,
            "passage": passage,
            "char_length": len(passage),
        })

passages_df = pd.DataFrame(passages)

if passages_df.empty:
    raise RuntimeError("No usable passages were extracted.")

print("Articles:", df["id"].nunique())
print("Usable passages:", len(passages_df))

print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)

print("Encoding passages...")
vectors = model.encode(
    passages_df["passage"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True,
).astype("float32")

index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

index_path = os.path.join(OUT_DIR, "factcheck_passages.faiss")
metadata_path = os.path.join(OUT_DIR, "factcheck_passages.csv")

faiss.write_index(index, index_path)
passages_df.to_csv(metadata_path, index=False, encoding="utf-8")

print("\nSaved FAISS index:", index_path)
print("Saved passage metadata:", metadata_path)
print("Indexed vectors:", index.ntotal)

# Diagnostic query only; this is not a relevance evaluation.
query = "Paul Ryan's plan includes 700 billion dollars in Medicare cuts"
exclude_article_id = "politifact6646"

query_vector = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True,
).astype("float32")

scores, ids = index.search(query_vector, min(10, index.ntotal))

print("\nDiagnostic query:", query)
print("Excluded article:", exclude_article_id)
print("\nTop 5 passages from other articles:")

shown = 0
seen_articles = set()

for score, idx in zip(scores[0], ids[0]):
    passage_row = passages_df.iloc[int(idx)]
    article_id = str(passage_row["article_id"])

    if article_id == exclude_article_id:
        continue

    # Show at most one passage per article for this diagnostic.
    if article_id in seen_articles:
        continue

    seen_articles.add(article_id)
    shown += 1

    print(f"\n{shown}. Article: {article_id}")
    print(f"   Paragraph: {passage_row['paragraph_no']}")
    print(f"   Similarity: {float(score):.4f}")
    print(f"   URL: {passage_row['news_url']}")
    print(f"   Passage: {passage_row['passage'][:500]}")

    if shown == 5:
        break