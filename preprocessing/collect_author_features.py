import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import newspaper
import trafilatura


INPUT_FILE = Path("data/processed/articles_with_text.csv")
CHECKPOINT_FILE = Path("data/credibility/author_features_checkpoint.csv")
OUTPUT_FILE = Path("data/credibility/author_features.csv")

# Start with 6 workers. If sites remain responsive, try 8.
MAX_WORKERS = 6
SAVE_EVERY = 25


def clean_author(value):
    """Normalize extracted author metadata."""
    if value is None:
        return None

    if isinstance(value, (list, tuple, set)):
        values = [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
        return "; ".join(values) if values else None

    value = str(value).strip()
    if not value or value.lower() in {"none", "null", "unknown", "nan"}:
        return None

    return value


def extract_newspaper(url):
    try:
        article = newspaper.article(url, language="en")
        return clean_author(article.authors), "newspaper4k"
    except Exception as exc:
        return None, f"newspaper4k_error_{type(exc).__name__}"


def extract_trafilatura(url):
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None, "trafilatura_fetch_failed"

        document = trafilatura.extract_with_metadata(
            downloaded,
            url=url
        )
        if document is None:
            return None, "trafilatura_no_document"

        return clean_author(document.author), "trafilatura"
    except Exception as exc:
        return None, f"trafilatura_error_{type(exc).__name__}"


def extract_author(url, article_title):
    """Extract author and classify the extraction outcome."""
    author, method = extract_newspaper(url)

    if not author:
        author2, method2 = extract_trafilatura(url)
        if author2:
            author, method = author2, method2
        else:
            method = f"{method}; {method2}"
            failed = (
                "error" in method
                or "fetch_failed" in method
                or "no_document" in method
            )
            if failed:
                return (
                    None,
                    pd.NA,
                    method,
                    "retrieval_or_extraction_failed"
                )
            return None, 0, method, "author_not_found"

    # Flag an exact author/title collision as suspicious.
    title = (
        str(article_title).strip()
        if pd.notna(article_title)
        else ""
    )
    if title and author.strip().casefold() == title.casefold():
        return None, pd.NA, method, "suspect_author_matches_title"

    return author, 1, method, "author_found"


def process_one_article(row):
    """Process one row; intended to run in a worker thread."""
    article_id = str(row["id"])
    url = str(row["retrieved_url"]).strip()

    try:
        author, present, method, status = extract_author(
            url,
            row.get("article_title")
        )
    except Exception as exc:
        author = None
        present = pd.NA
        method = f"unexpected_error_{type(exc).__name__}"
        status = "unexpected_error"

    return {
        "id": article_id,
        "news_url": row.get("news_url"),
        "retrieved_url": url,
        "article_title": row.get("article_title"),
        "author_names": author,
        "author_present": present,
        "extraction_method": method,
        "extraction_status": status
    }


def save_checkpoint(rows):
    """Write progress to the checkpoint CSV."""
    if not rows:
        return

    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CHECKPOINT_FILE, index=False)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, dtype={"id": str})

    required = {
        "id", "news_url", "retrieved_url",
        "article_title", "text", "retrieval_status"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    # Only process collected articles with text and a usable retrieved URL.
    eligible = df[
        df["text"].notna()
        & df["retrieved_url"].notna()
        & df["retrieved_url"].astype(str).str.strip().ne("")
        & df["retrieval_status"].astype(str).str.lower().eq("success")
    ].copy()
    eligible["id"] = eligible["id"].astype(str)

    # Resume from the checkpoint, if present.
    if CHECKPOINT_FILE.exists():
        previous = pd.read_csv(CHECKPOINT_FILE, dtype={"id": str})
        completed_ids = set(previous["id"].dropna().astype(str))
        results = previous.to_dict("records")
        print(f"Loaded {len(completed_ids)} previously processed records.")
    else:
        completed_ids = set()
        results = []

    pending = eligible[~eligible["id"].isin(completed_ids)].copy()

    print(f"Eligible articles: {len(eligible)}")
    print(f"Already processed: {len(completed_ids)}")
    print(f"Remaining: {len(pending)}")
    print(f"Parallel workers: {MAX_WORKERS}")

    processed_since_save = 0
    total_pending = len(pending)

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(process_one_article, row): str(row["id"])
                for _, row in pending.iterrows()
            }

            for completed, future in enumerate(
                as_completed(futures),
                start=1
            ):
                article_id = futures[future]

                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "id": article_id,
                        "news_url": None,
                        "retrieved_url": None,
                        "article_title": None,
                        "author_names": None,
                        "author_present": pd.NA,
                        "extraction_method":
                            f"worker_error_{type(exc).__name__}",
                        "extraction_status": "unexpected_error"
                    }

                results.append(result)
                completed_ids.add(article_id)
                processed_since_save += 1

                print(
                    f"[{completed}/{total_pending}] "
                    f"{article_id} | "
                    f"author_present={result['author_present']} | "
                    f"{result['extraction_status']}"
                )

                if processed_since_save >= SAVE_EVERY:
                    save_checkpoint(results)
                    processed_since_save = 0
                    print(f"Checkpoint saved: {len(results)} records")

    except KeyboardInterrupt:
        print("\nInterrupted. Saving completed results...")
        save_checkpoint(results)
        print("Checkpoint saved. Run the script again to resume.")
        return

    # Save final checkpoint and final output.
    save_checkpoint(results)

    result_df = pd.DataFrame(results)
    result_df["author_present"] = pd.to_numeric(
        result_df["author_present"],
        errors="coerce"
    ).astype("Int64")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("AUTHOR FEATURE COLLECTION COMPLETE")
    print("=" * 65)
    print("Eligible articles:", len(eligible))
    print("Processed records:", len(result_df))
    print("Author found:", int(result_df["author_present"].eq(1).sum()))
    print("Author not found:", int(result_df["author_present"].eq(0).sum()))
    print("Unknown:", int(result_df["author_present"].isna().sum()))
    print("Output:", OUTPUT_FILE)
    print("Checkpoint:", CHECKPOINT_FILE)


if __name__ == "__main__":
    main()
