"""
Pilot collector for Google Fact Check Tools API.

Reads 20 reproducibly sampled training articles with non-empty text,
searches Google Fact Check Tools, and writes candidate fact-check results
to a separate CSV. It does not modify the source dataset or use labels
to construct queries or filter evidence.
"""

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

INPUT_CSV = Path("data/processed/splits/train.csv")
OUTPUT_CSV = Path("results/external_evidence_pilot20.csv")
API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
SAMPLE_SIZE = 20
RANDOM_SEED = 42
PAGE_SIZE = 5
TIMEOUT_SECONDS = 30


def make_query(text: str, max_chars: int = 350) -> str:
    """Create a short search query from the beginning of the article text."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned or cleaned.lower() == "nan":
        return ""

    # Prefer the first one or two sentence-like units; then cap length.
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    query = " ".join(parts[:2]).strip()
    if len(query) < 60:
        query = cleaned
    return query[:max_chars].strip()


def main() -> None:
    api_key = os.getenv("FACTCHECK_API_KEY")
    if not api_key:
        raise SystemExit(
            "FACTCHECK_API_KEY is missing. Set it in this PowerShell session first."
        )
    if not INPUT_CSV.exists():
        raise SystemExit(f"Input CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    required = {"id", "text", "domain", "news_url"}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"Required columns missing from train CSV: {sorted(missing)}")

    eligible = df[df["text"].notna()].copy()
    eligible = eligible[eligible["text"].astype(str).str.strip().ne("")]
    if eligible.empty:
        raise SystemExit("No training rows with non-empty article text were found.")

    sample = eligible.sample(
        n=min(SAMPLE_SIZE, len(eligible)),
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    collected_at = datetime.now(timezone.utc).isoformat()
    output_rows = []

    session = requests.Session()
    for index, row in sample.iterrows():
        article_id = str(row["id"])
        query = make_query(row["text"])
        base = {
            "article_id": article_id,
            "domain": str(row.get("domain", "")),
            "news_url": str(row.get("news_url", "")),
            "query": query,
            "collection_timestamp_utc": collected_at,
        }

        if not query:
            output_rows.append({
                **base,
                "match_status": "empty_query",
                "candidate_claim": "",
                "publisher": "",
                "rating": "",
                "review_url": "",
                "claim_date": "",
                "review_date": "",
                "api_error": "",
            })
            continue

        try:
            response = session.get(
                API_URL,
                params={
                    "query": query,
                    "pageSize": PAGE_SIZE,
                    "key": api_key,
                },
                timeout=TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
            claims = payload.get("claims", [])

            review_rows = []
            for claim in claims:
                for review in claim.get("claimReview", []) or []:
                    publisher = review.get("publisher") or {}
                    review_rows.append({
                        **base,
                        "match_status": "candidate_match",
                        "candidate_claim": claim.get("text", ""),
                        "publisher": publisher.get("name", ""),
                        "rating": review.get("textualRating", ""),
                        "review_url": review.get("url", ""),
                        "claim_date": claim.get("claimDate", ""),
                        "review_date": review.get("reviewDate", ""),
                        "api_error": "",
                    })

            if review_rows:
                output_rows.extend(review_rows)
            else:
                output_rows.append({
                    **base,
                    "match_status": "no_match",
                    "candidate_claim": "",
                    "publisher": "",
                    "rating": "",
                    "review_url": "",
                    "claim_date": "",
                    "review_date": "",
                    "api_error": "",
                })

            print(
                f"[{index + 1}/{len(sample)}] {article_id}: "
                f"{len(review_rows)} candidate review(s)"
            )
        except requests.RequestException as exc:
            output_rows.append({
                **base,
                "match_status": "api_error",
                "candidate_claim": "",
                "publisher": "",
                "rating": "",
                "review_url": "",
                "claim_date": "",
                "review_date": "",
                "api_error": str(exc),
            })
            print(f"[{index + 1}/{len(sample)}] {article_id}: API error")

        # Be gentle with the API; this is only a small pilot.
        time.sleep(0.25)

    result = pd.DataFrame(output_rows)
    result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print("\nPilot complete.")
    print(f"Articles sampled: {len(sample)}")
    print(f"Output rows (one per review or status): {len(result)}")
    print(f"Status counts:\n{result['match_status'].value_counts(dropna=False).to_string()}")
    print(f"Saved to: {OUTPUT_CSV}")
    print("\nReminder: candidate matches are not confirmed article-level evidence.")
    print("A no_match result does not mean the article is true or false.")


if __name__ == "__main__":
    main()
