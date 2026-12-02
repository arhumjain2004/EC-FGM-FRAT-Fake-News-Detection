import pandas as pd
import re
import tldextract
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================

INPUT_FILE = Path(
    "data/processed/articles_with_text.csv"
)

OUTPUT_FILE = Path(
    "data/credibility/source_features_base.csv"
)


# =========================================================
# DOMAIN EXTRACTION
# =========================================================

def extract_domain(url):
    """
    Extract registered domain from a URL.

    Example:
        https://www.cnn.com/article/123
        -> cnn.com
    """

    if pd.isna(url):
        return ""

    url = str(url).strip()

    if not url:
        return ""

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        result = tldextract.extract(url)

        if result.domain and result.suffix:
            return (
                result.domain
                + "."
                + result.suffix
            )

        return ""

    except Exception:
        return ""


# =========================================================
# SOURCE TYPE
# =========================================================

def classify_source_type(domain):
    """
    Coarse source-type classification.

    This is descriptive, not a credibility score.
    """

    if not domain:
        return "unknown"

    domain = domain.lower()

    # News organizations / publishers
    news_domains = [
        "cnn.com",
        "bbc.com",
        "bbc.co.uk",
        "nytimes.com",
        "washingtonpost.com",
        "foxnews.com",
        "nbcnews.com",
        "cbsnews.com",
        "abcnews.go.com",
        "reuters.com",
        "apnews.com",
        "usatoday.com",
        "npr.org",
        "theguardian.com",
        "politico.com",
        "huffpost.com",
        "buzzfeed.com",
        "newsweek.com",
        "time.com",
    ]

    if domain in news_domains:
        return "news"

    # Fact-checking organizations
    factcheck_domains = [
        "politifact.com",
        "snopes.com",
        "factcheck.org",
        "fullfact.org",
        "apnews.com",
    ]

    if domain in factcheck_domains:
        return "fact_check"

    # Social platforms
    social_domains = [
        "facebook.com",
        "twitter.com",
        "x.com",
        "youtube.com",
        "instagram.com",
        "tiktok.com",
        "reddit.com",
    ]

    if domain in social_domains:
        return "social"

    # Forums / discussion sites
    forum_domains = [
        "reddit.com",
        "quora.com",
        "forums",
    ]

    if (
        domain in forum_domains
        or "forum" in domain
    ):
        return "forum"

    return "other"


# =========================================================
# REFERENCES DETECTION
# =========================================================

def detect_references(text):
    """
    Conservative heuristic for detecting references/citations
    in the available article text.

    This is only a proxy because the original HTML structure
    is not available in the processed CSV.
    """

    if pd.isna(text):
        return 0

    text = str(text)

    if not text.strip():
        return 0

    patterns = [
        r"\breferences\b",
        r"\bsources\b",
        r"\bcitations\b",
        r"\bbibliography\b",
        r"\baccording to\b",
        r"\breported by\b",
        r"\bsource:\b",
    ]

    for pattern in patterns:

        if re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        ):
            return 1

    return 0


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("BUILDING BASE SOURCE FEATURES")
    print("=" * 70)

    print("\nLoading:")
    print(INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE
    )

    print(
        "\nTotal records:",
        len(df)
    )

    # -----------------------------------------------------
    # DOMAIN
    # -----------------------------------------------------

    print(
        "\nExtracting domains..."
    )

    df["domain"] = df[
        "news_url"
    ].apply(
        extract_domain
    )

    # -----------------------------------------------------
    # HTTPS
    # -----------------------------------------------------

    print(
        "Creating HTTPS feature..."
    )

    df["https"] = (
        df["news_url"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.startswith("https://")
        .astype(int)
    )

    # -----------------------------------------------------
    # SOURCE TYPE
    # -----------------------------------------------------

    print(
        "Classifying source types..."
    )

    df["source_type"] = df[
        "domain"
    ].apply(
        classify_source_type
    )

    # -----------------------------------------------------
    # PUBLICATION DATE
    # -----------------------------------------------------

    print(
        "Creating publication-date feature..."
    )

    df["publication_date_present"] = (
        df["publish_date"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    # -----------------------------------------------------
    # REFERENCES
    # -----------------------------------------------------

    print(
        "Detecting references..."
    )

    df["references_present"] = (
        df["text"]
        .fillna("")
        .apply(
            detect_references
        )
    )

    # -----------------------------------------------------
    # KEEP IMPORTANT COLUMNS
    # -----------------------------------------------------

    output_columns = [
        "id",
        "news_url",
        "retrieved_url",
        "domain",
        "label",
        "dataset",
        "https",
        "source_type",
        "publication_date_present",
        "references_present",
    ]

    output = df[
        output_columns
    ].copy()

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        "\nSaved:"
    )

    print(
        OUTPUT_FILE
    )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print(
        "\nSource type distribution:"
    )

    print(
        output[
            "source_type"
        ].value_counts(
            dropna=False
        )
    )

    print(
        "\nHTTPS distribution:"
    )

    print(
        output[
            "https"
        ].value_counts(
            dropna=False
        )
    )

    print(
        "\nPublication date:"
    )

    print(
        output[
            "publication_date_present"
        ].value_counts(
            dropna=False
        )
    )

    print(
        "\nReferences:"
    )

    print(
        output[
            "references_present"
        ].value_counts(
            dropna=False
        )
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "BASE SOURCE FEATURES COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()