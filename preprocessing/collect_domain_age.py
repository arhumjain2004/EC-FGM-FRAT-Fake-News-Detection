import pandas as pd
import requests
import time
from pathlib import Path


# ============================================================
# FILES
# ============================================================

INPUT_FILE = Path("data/credibility/unique_domains.csv")

OUTPUT_FILE = Path(
    "data/credibility/domain_metadata_rdap.csv"
)

CHECKPOINT_FILE = Path(
    "data/credibility/domain_age_checkpoint.csv"
)


# ============================================================
# SETTINGS
# ============================================================

TIMEOUT = 15

MAX_RETRIES = 3

RETRY_DELAY = 2

SAVE_EVERY = 25


# ============================================================
# RDAP LOOKUP
# ============================================================

def get_creation_date(domain):

    domain = str(domain).strip().lower()

    if not domain or domain == "nan":
        return None, "invalid_domain"

    url = f"https://rdap.org/domain/{domain}"

    headers = {
        "User-Agent": "EC-FGM-FRAT-Research/1.0"
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = requests.get(
                url,
                timeout=TIMEOUT,
                headers=headers
            )

            # Successful response
            if response.status_code == 200:

                data = response.json()

                events = data.get("events", [])

                for event in events:

                    action = str(
                        event.get("eventAction", "")
                    ).lower()

                    if action in [
                        "registration",
                        "creation",
                        "created"
                    ]:

                        date = event.get("eventDate")

                        if date:
                            return date, "success"

                return None, "creation_date_not_found"

            # Not found
            if response.status_code == 404:
                return None, "http_404"

            # Rate limit
            if response.status_code == 429:

                print(
                    f"    Rate limited. "
                    f"Waiting {RETRY_DELAY * attempt}s..."
                )

                time.sleep(RETRY_DELAY * attempt)

                continue

            # Other HTTP error
            if response.status_code >= 500:

                print(
                    f"    Server error "
                    f"{response.status_code}. "
                    f"Retry {attempt}/{MAX_RETRIES}"
                )

                time.sleep(RETRY_DELAY)

                continue

            return None, f"http_{response.status_code}"

        except requests.exceptions.Timeout:

            print(
                f"    Timeout "
                f"{attempt}/{MAX_RETRIES}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

        except requests.exceptions.RequestException as e:

            print(
                f"    Request error: "
                f"{type(e).__name__}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

        except Exception as e:

            print(
                f"    Unexpected error: "
                f"{type(e).__name__}"
            )

            return None, f"error_{type(e).__name__}"

    return None, "failed_after_retries"


# ============================================================
# DOMAIN AGE
# ============================================================

def calculate_age_years(creation_date):

    if not creation_date:
        return None

    try:

        created = pd.to_datetime(
            creation_date,
            utc=True
        )

        now = pd.Timestamp.now(tz="UTC")

        age_days = (
            now - created
        ).total_seconds() / 86400

        age_years = (
            age_days / 365.2425
        )

        # Avoid negative ages caused by bad/future data
        if age_years < 0:
            return None

        return round(age_years, 2)

    except Exception:

        return None


# ============================================================
# LOAD PREVIOUS CHECKPOINT
# ============================================================

def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return pd.DataFrame(
            columns=[
                "domain",
                "creation_date",
                "domain_age",
                "status"
            ]
        )

    try:

        checkpoint = pd.read_csv(
            CHECKPOINT_FILE
        )

        print(
            f"Loaded checkpoint: "
            f"{len(checkpoint)} domains"
        )

        return checkpoint

    except Exception as e:

        print(
            "Could not read checkpoint:",
            e
        )

        return pd.DataFrame(
            columns=[
                "domain",
                "creation_date",
                "domain_age",
                "status"
            ]
        )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(results):

    result_df = pd.DataFrame(results)

    CHECKPOINT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Temporary file prevents partial CSV
    temp_file = CHECKPOINT_FILE.with_suffix(
        ".tmp.csv"
    )

    result_df.to_csv(
        temp_file,
        index=False
    )

    temp_file.replace(
        CHECKPOINT_FILE
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("EC-FGM-FRAT DOMAIN AGE COLLECTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load domains
    # --------------------------------------------------------

    df = pd.read_csv(
        INPUT_FILE
    )

    domains = (
        df["domain"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )

    domains = (
        domains[
            domains != ""
        ]
        .drop_duplicates()
        .tolist()
    )

    print(
        f"\nTotal unique domains: {len(domains)}"
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = load_checkpoint()

    completed = set(
        checkpoint["domain"]
        .astype(str)
        .str.lower()
        .tolist()
    )

    results = checkpoint.to_dict(
        orient="records"
    )

    remaining = [
        domain
        for domain in domains
        if domain not in completed
    ]

    print(
        f"Already completed: {len(completed)}"
    )

    print(
        f"Remaining: {len(remaining)}"
    )

    if not remaining:

        print(
            "\nAll domains already processed."
        )

    # --------------------------------------------------------
    # Process domains
    # --------------------------------------------------------

    for index, domain in enumerate(
        remaining,
        start=1
    ):

        print(
            f"[{index}/{len(remaining)}] "
            f"{domain}"
        )

        creation_date, status = (
            get_creation_date(domain)
        )

        domain_age = calculate_age_years(
            creation_date
        )

        result = {
            "domain": domain,
            "creation_date": creation_date,
            "domain_age": domain_age,
            "status": status
        }

        results.append(result)

        print(
            f"    status: {status}"
        )

        if domain_age is not None:

            print(
                f"    age: "
                f"{domain_age} years"
            )

        # ----------------------------------------------------
        # Save checkpoint periodically
        # ----------------------------------------------------

        if (
            index % SAVE_EVERY == 0
            or index == len(remaining)
        ):

            save_checkpoint(results)

            print(
                f"    CHECKPOINT SAVED "
                f"({len(results)} total)"
            )

        # Small delay to avoid hammering RDAP
        time.sleep(0.2)

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    final_df = pd.DataFrame(results)

    final_df = final_df.drop_duplicates(
        subset=["domain"],
        keep="last"
    )

    final_df = final_df.sort_values(
        "domain"
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Also update domain_metadata.csv
    metadata_file = Path(
        "data/credibility/domain_metadata.csv"
    )

    metadata = pd.DataFrame({
        "domain": final_df["domain"],
        "domain_age": final_df["domain_age"],
        "domain_reputation": pd.NA,
        "factcheck_history": pd.NA
    })

    metadata.to_csv(
        metadata_file,
        index=False
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    total = len(final_df)

    successful = (
        final_df["domain_age"]
        .notna()
        .sum()
    )

    missing = total - successful

    print("\n")
    print("=" * 70)
    print("DOMAIN AGE COLLECTION COMPLETE")
    print("=" * 70)

    print(
        f"Total domains: {total}"
    )

    print(
        f"Domain ages found: {successful}"
    )

    print(
        f"Domain ages unavailable: {missing}"
    )

    if total > 0:

        print(
            f"Coverage: "
            f"{successful / total * 100:.2f}%"
        )

    print(
        "\nRDAP results:"
    )

    print(
        final_df["status"]
        .value_counts()
        .to_string()
    )

    print(
        "\nSaved:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        metadata_file
    )

    print(
        CHECKPOINT_FILE
    )


if __name__ == "__main__":
    main()