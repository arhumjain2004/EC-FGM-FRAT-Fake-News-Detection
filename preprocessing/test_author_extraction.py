import pandas as pd
import newspaper
import trafilatura
import time
from pathlib import Path

INPUT_FILE = Path("data/processed/articles_with_text.csv")
OUTPUT_FILE = Path("data/credibility/author_extraction_test.csv")
TEST_SIZE = 10
REQUEST_DELAY = 0.5


def clean_author(value):
    """Normalize an extracted author value."""
    if value is None:
        return None

    if isinstance(value, (list, tuple, set)):
        authors = [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
        return "; ".join(authors) if authors else None

    value = str(value).strip()
    if not value or value.lower() in {"none", "null", "unknown", "nan"}:
        return None
    return value


def extract_author_newspaper(url):
    """Try extracting authors with Newspaper4k."""
    try:
        article = newspaper.article(url, language="en")
        return clean_author(article.authors), "newspaper4k"
    except Exception as exc:
        return None, f"newspaper4k_error_{type(exc).__name__}"


def extract_author_trafilatura(url):
    """Try extracting author metadata with Trafilatura."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None, "trafilatura_fetch_failed"

        document = trafilatura.extract_with_metadata(downloaded, url=url)
        if document is None:
            return None, "trafilatura_no_document"

        return clean_author(document.author), "trafilatura"
    except Exception as exc:
        return None, f"trafilatura_error_{type(exc).__name__}"


def extract_author(url):
    """
    Try Newspaper4k first, then Trafilatura.
    Failed retrieval/extraction is NA, not an assumed author absence.
    """
    author, method = extract_author_newspaper(url)
    if author:
        return author, 1, method, "author_found"

    author2, method2 = extract_author_trafilatura(url)
    if author2:
        return author2, 1, method2, "author_found"

    combined_method = f"{method}; {method2}"
    failed = (
        "error" in method
        or "fetch_failed" in method2
        or "no_document" in method2
        or "error" in method2
    )

    if failed:
        return None, pd.NA, combined_method, "retrieval_or_extraction_failed"

    return None, 0, combined_method, "author_not_found"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    required_columns = {
        "id", "news_url", "retrieved_url", "article_title",
        "text", "retrieval_status"
    }
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

    eligible = df[
        df["text"].notna()
        & df["retrieved_url"].notna()
        & (df["retrieved_url"].astype(str).str.strip() != "")
        & df["retrieval_status"].astype(str).str.lower().eq("success")
    ].copy()

    sample = eligible.head(TEST_SIZE)
    print("Eligible articles:", len(eligible))
    print("Testing articles:", len(sample))

    results = []
    for index, (_, row) in enumerate(sample.iterrows(), start=1):
        url = str(row["retrieved_url"]).strip()
        title = str(row["article_title"]).strip() if pd.notna(row["article_title"]) else ""

        print(f"\n[{index}/{len(sample)}] {url}")
        author, present, method, status = extract_author(url)

        # Conservative quality check for an exact author/title collision.
        if author and title and author.strip().casefold() == title.casefold():
            author = None
            present = pd.NA
            status = "suspect_author_matches_title"

        results.append({
            "id": row.get("id"),
            "news_url": row.get("news_url"),
            "retrieved_url": url,
            "article_title": row.get("article_title"),
            "author_names": author,
            "author_present": present,
            "extraction_method": method,
            "extraction_status": status
        })

        print("Author:", author)
        print("author_present:", present)
        print("Method:", method)
        print("Status:", status)
        time.sleep(REQUEST_DELAY)

    result_df = pd.DataFrame(results)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_FILE, index=False)

    present_numeric = pd.to_numeric(result_df["author_present"], errors="coerce")
    print("\n" + "=" * 60)
    print("AUTHOR EXTRACTION TEST COMPLETE")
    print("=" * 60)
    print("Tested:", len(result_df))
    print("Author found:", int(present_numeric.eq(1).sum()))
    print("Author not found:", int(present_numeric.eq(0).sum()))
    print("Unknown:", int(present_numeric.isna().sum()))
    print("Saved:", OUTPUT_FILE)

    if not result_df.empty:
        print("\nResults:")
        print(result_df[
            ["article_title", "author_names", "author_present", "extraction_status"]
        ].to_string(index=False))


if __name__ == "__main__":
    main()
