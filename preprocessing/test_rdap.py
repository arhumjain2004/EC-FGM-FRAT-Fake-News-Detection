import pandas as pd
import requests
from datetime import datetime, timezone
from pathlib import Path


INPUT_FILE = Path("data/credibility/unique_domains.csv")
OUTPUT_FILE = Path("data/credibility/rdap_test_10.csv")

TIMEOUT = 15


def get_creation_date(domain):
    """
    Query RDAP for a domain and return its creation date.
    """

    domain = str(domain).strip().lower()

    if not domain or domain == "nan":
        return None, "invalid_domain"

    url = f"https://rdap.org/domain/{domain}"

    try:
        response = requests.get(
            url,
            timeout=TIMEOUT,
            headers={
                "User-Agent": "EC-FGM-FRAT-Research/1.0"
            }
        )

        if response.status_code != 200:
            return None, f"http_{response.status_code}"

        data = response.json()

        events = data.get("events", [])

        for event in events:
            action = str(event.get("eventAction", "")).lower()

            if action in ["registration", "creation", "created"]:
                date = event.get("eventDate")

                if date:
                    return date, "success"

        return None, "creation_date_not_found"

    except requests.exceptions.Timeout:
        return None, "timeout"

    except requests.exceptions.RequestException as e:
        return None, f"request_error:{type(e).__name__}"

    except Exception as e:
        return None, f"error:{type(e).__name__}"


def calculate_age_years(creation_date):
    """
    Calculate domain age in years from the creation date.
    """

    if not creation_date:
        return None

    try:
        created = pd.to_datetime(creation_date, utc=True)

        now = pd.Timestamp.now(tz="UTC")

        age_days = (now - created).total_seconds() / 86400

        return round(age_days / 365.2425, 2)

    except Exception:
        return None


def main():

    print("Loading domains...")

    df = pd.read_csv(INPUT_FILE)

    print("Total domains available:", len(df))

    # Select first 10 non-empty domains
    test_domains = (
        df["domain"]
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .head(10)
        .tolist()
    )

    print("\nTesting RDAP on these domains:")
    for domain in test_domains:
        print(" -", domain)

    results = []

    print("\nStarting RDAP test...\n")

    for i, domain in enumerate(test_domains, start=1):

        print(f"[{i}/{len(test_domains)}] {domain}")

        creation_date, status = get_creation_date(domain)

        age_years = calculate_age_years(creation_date)

        result = {
            "domain": domain,
            "creation_date": creation_date,
            "domain_age": age_years,
            "status": status
        }

        results.append(result)

        print("   creation date:", creation_date)
        print("   domain age:", age_years)
        print("   status:", status)
        print()

    result_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 60)
    print("RDAP TEST COMPLETE")
    print("=" * 60)

    print("\nResults:")
    print(result_df.to_string(index=False))

    print("\nSaved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()