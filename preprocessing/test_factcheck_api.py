
import os
import time
import requests
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/credibility/unique_domains.csv")
OUTPUT_FILE = Path("data/credibility/factcheck_api_details_test.csv")

API_URL = (
    "https://factchecktools.googleapis.com/"
    "v1alpha1/claims:search"
)
API_KEY = os.getenv("FACTCHECK_API_KEY")


def search_fact_checks(domain):
    if not API_KEY:
        raise RuntimeError(
            "FACTCHECK_API_KEY environment variable is not set."
        )

    params = {
        "key": API_KEY,
        "query": domain,
        "pageSize": 10
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=30
    )
    response.raise_for_status()
    return response.json()


def main():
    if not API_KEY:
        print("ERROR: FACTCHECK_API_KEY is not set.")
        return

    df = pd.read_csv(INPUT_FILE)

    domains = (
        df["domain"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .head(10)
        .tolist()
    )

    all_rows = []

    for i, domain in enumerate(domains, start=1):
        print(f"[{i}/{len(domains)}] Searching: {domain}")

        try:
            data = search_fact_checks(domain)
            claims = data.get("claims", [])

            if not claims:
                all_rows.append({
                    "queried_domain": domain,
                    "claim_text": None,
                    "publisher": None,
                    "review_title": None,
                    "textual_rating": None,
                    "review_date": None,
                    "review_url": None,
                    "status": "no_results"
                })
                print("    No matching claims returned.")

            for claim in claims:
                claim_text = claim.get("text", "")

                reviews = claim.get("claimReview", [])

                if not reviews:
                    all_rows.append({
                        "queried_domain": domain,
                        "claim_text": claim_text,
                        "publisher": None,
                        "review_title": None,
                        "textual_rating": None,
                        "review_date": None,
                        "review_url": None,
                        "status": "claim_without_review"
                    })

                for review in reviews:
                    publisher_info = review.get("publisher", {})

                    all_rows.append({
                        "queried_domain": domain,
                        "claim_text": claim_text,
                        "publisher": publisher_info.get("name"),
                        "review_title": review.get("title"),
                        "textual_rating": review.get("textualRating"),
                        "review_date": review.get("reviewDate"),
                        "review_url": review.get("url"),
                        "status": "success"
                    })

            print(f"    Claims returned: {len(claims)}")

        except requests.HTTPError as e:
            status_code = (
                e.response.status_code
                if e.response is not None else None
            )
            print(f"    HTTP error: {status_code}")

            all_rows.append({
                "queried_domain": domain,
                "claim_text": None,
                "publisher": None,
                "review_title": None,
                "textual_rating": None,
                "review_date": None,
                "review_url": None,
                "status": f"http_error_{status_code}"
            })

        except requests.RequestException as e:
            print(f"    Request error: {type(e).__name__}")

            all_rows.append({
                "queried_domain": domain,
                "claim_text": None,
                "publisher": None,
                "review_title": None,
                "textual_rating": None,
                "review_date": None,
                "review_url": None,
                "status": "request_error"
            })

        time.sleep(0.5)

    result = pd.DataFrame(all_rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nTEST COMPLETE")
    print(f"Rows saved: {len(result)}")
    print(f"Output: {OUTPUT_FILE}")

    if not result.empty:
        print("\nResults by queried domain:")
        print(
            result.groupby("queried_domain")
            .size()
            .to_string()
        )

        print("\nSample returned reviews:")
        print(
            result[
                [
                    "queried_domain",
                    "publisher",
                    "review_title",
                    "textual_rating",
                    "review_date"
                ]
            ].head(10).to_string(index=False)
        )


if __name__ == "__main__":
    main()