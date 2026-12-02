import os
import requests
import pandas as pd

api_key = os.getenv("FACTCHECK_API_KEY")
if not api_key:
    raise RuntimeError("FACTCHECK_API_KEY is not set")

df = pd.read_csv("data/processed/splits/train.csv")
row = df.iloc[0]

# Use a short excerpt from the actual article as the search query.
text = str(row["text"])
query = text[:500].strip()

print("Article ID:", row["id"])
print("Dataset label:", row["label"])
print("Domain:", row["domain"])
print("Search query:", query[:250], "...")

response = requests.get(
    "https://factchecktools.googleapis.com/v1alpha1/claims:search",
    params={"query": query, "pageSize": 3, "key": api_key},
    timeout=30,
)
response.raise_for_status()

claims = response.json().get("claims", [])
print("\nMatching fact-checks:", len(claims))

for claim in claims:
    print("\nClaim:", claim.get("text", ""))
    for review in claim.get("claimReview", []):
        print("Publisher:", review.get("publisher", {}).get("name", ""))
        print("Rating:", review.get("textualRating", ""))
        print("Review URL:", review.get("url", ""))
