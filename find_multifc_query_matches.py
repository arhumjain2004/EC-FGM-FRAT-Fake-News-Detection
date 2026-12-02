import json
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CLAIMS_PATH = (
    r"data\external\fact_checking"
    r"\domain-adaptation-datasets-for-fact-checking-main"
    r"\MultiFC\claims"
)

QUERIES = {
    "claim_001": "Paul Ryan's plan includes 700 billion dollars in Medicare cuts",
    "claim_002": "The U.S. Senate health care bill reduces Medicare costs",
    "claim_003": "Warren Buffett says the super-rich pay lower tax rates than other taxpayers",
    "claim_004": "Marco Rubio says Ted Cruz voted for defense cuts",
    "claim_005": "Barack Obama says Mitt Romney refused to say whether he supported the Lilly Ledbetter bill",
}

# Load claim IDs and text only; do not use verdict labels.
claims = []
with open(CLAIMS_PATH, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        item = json.loads(line)
        claims.append({
            "id": item.get("id", ""),
            "text": item.get("text", "")
        })

print(f"Loaded {len(claims):,} MultiFC claims")

texts = [c["text"] for c in claims]
query_ids = list(QUERIES.keys())
query_texts = [QUERIES[qid] for qid in query_ids]

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=300000
)

matrix = vectorizer.fit_transform(texts + query_texts)
claim_matrix = matrix[:len(texts)]
query_matrix = matrix[len(texts):]

scores = cosine_similarity(query_matrix, claim_matrix)

results = []
for i, query_id in enumerate(query_ids):
    top_indices = scores[i].argsort()[::-1][:5]

    print(f"\n{'=' * 80}")
    print(f"{query_id}: {QUERIES[query_id]}")

    for rank, idx in enumerate(top_indices, start=1):
        claim = claims[idx]
        score = float(scores[i, idx])

        print(f"\nRank {rank} | score {score:.4f} | ID {claim['id']}")
        print(f"Text: {claim['text'][:700]}")

        results.append({
            "query_id": query_id,
            "query_claim": QUERIES[query_id],
            "rank": rank,
            "candidate_ref_id": claim["id"],
            "similarity": score,
            "candidate_claim_text": claim["text"]
        })

out_path = r"results\multifc_query_claim_candidates.csv"
pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"\nSaved candidates to: {out_path}")