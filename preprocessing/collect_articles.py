import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from urllib.parse import quote

import pandas as pd
import requests
import trafilatura
from bs4 import BeautifulSoup
from newspaper import Article


# =========================================================
# FILE SETTINGS
# =========================================================

INPUT_FILE = "data/processed/all_articles.csv"

OUTPUT_FILE = "data/processed/articles_with_text.csv"

CHECKPOINT_FILE = (
    "data/processed/article_collection_checkpoint.csv"
)


# =========================================================
# COLLECTION SETTINGS
# =========================================================

TOTAL_ARTICLES = 23194  # informational; actual CSV length is used

REQUEST_TIMEOUT = 20

# Small delay per worker request. Four workers means the collector
# remains much faster than sequential processing while being conservative
# with publisher/Wayback servers.
DELAY_SECONDS = 0.2

# Moderate network concurrency. This does NOT change extraction logic.
MAX_WORKERS = 8
BATCH_SIZE = 20

# Save checkpoint frequently so an interruption loses little progress.
SAVE_EVERY = 20


# =========================================================
# HTTP SETTINGS
# =========================================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0 Safari/537.36"
    )
}


# One requests.Session per worker thread.
# This improves connection reuse without sharing a Session across threads.
_thread_local = threading.local()


def get_session():
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update(HEADERS)
        _thread_local.session = session
    return _thread_local.session


# =========================================================
# URL NORMALIZATION
# =========================================================

def normalize_url(url):

    # Handle None
    if url is None:
        return None

    # Handle pandas NaN
    try:
        if pd.isna(url):
            return None
    except Exception:
        pass

    # Convert to string
    url = str(url).strip()

    # Empty URL
    if not url:
        return None

    # Text representations of missing values
    if url.lower() in [
        "nan",
        "none",
        "null"
    ]:
        return None

    # Already has HTTP
    if url.startswith("http://"):
        return url

    # Already has HTTPS
    if url.startswith("https://"):
        return url

    # Add HTTPS
    return "https://" + url


# =========================================================
# METHOD 1: NEWSPAPER
# =========================================================

def extract_with_newspaper(url):

    try:

        article = Article(url)

        article.config.request_timeout = (
            REQUEST_TIMEOUT
        )

        article.download()

        article.parse()

        text = article.text.strip()

        if len(text) >= 200:

            return {
                "text": text,
                "title": article.title,
                "publish_date": (
                    str(article.publish_date)
                    if article.publish_date
                    else ""
                ),
                "method": "newspaper",
            }

    except Exception:
        pass

    return None


# =========================================================
# METHOD 2: TRAFILATURA
# =========================================================

def extract_with_trafilatura(url):

    try:

        response = get_session().get(
            url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        if response.status_code != 200:
            return None

        html = response.text

        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            favor_precision=True
        )

        if text and len(text.strip()) >= 200:

            soup = BeautifulSoup(
                html,
                "html.parser"
            )

            title = ""

            if soup.title:

                title = soup.title.get_text(
                    strip=True
                )

            return {
                "text": text.strip(),
                "title": title,
                "publish_date": "",
                "method": "trafilatura",
            }

    except Exception:
        pass

    return None


# =========================================================
# METHOD 3: BEAUTIFULSOUP
# =========================================================

def extract_with_beautifulsoup(url):

    try:

        response = get_session().get(
            url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        if response.status_code != 200:
            return None

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Remove non-article elements
        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form",
            "noscript"
        ]):

            element.decompose()

        paragraphs = []

        for p in soup.find_all("p"):

            text = p.get_text(
                " ",
                strip=True
            )

            if len(text) >= 40:

                paragraphs.append(text)

        article_text = "\n".join(
            paragraphs
        )

        if len(article_text) >= 200:

            title = ""

            if soup.title:

                title = soup.title.get_text(
                    strip=True
                )

            return {
                "text": article_text,
                "title": title,
                "publish_date": "",
                "method": "beautifulsoup",
            }

    except Exception:
        pass

    return None


# =========================================================
# METHOD 4: WAYBACK MACHINE
# =========================================================

def get_wayback_url(url):

    try:

        encoded_url = quote(
            url,
            safe=""
        )

        cdx_url = (
            "https://web.archive.org/cdx/search/cdx"
            f"?url={encoded_url}"
            "&output=json"
            "&filter=statuscode:200"
            "&fl=timestamp,original"
            "&collapse=digest"
            "&limit=1"
        )

        response = get_session().get(
            cdx_url,
            timeout=REQUEST_TIMEOUT
        )

        if response.status_code != 200:
            return None

        data = response.json()

        if len(data) < 2:
            return None

        timestamp = data[1][0]

        original = data[1][1]

        return (
            f"https://web.archive.org/web/"
            f"{timestamp}/{original}"
        )

    except Exception:
        return None


# =========================================================
# ARTICLE COLLECTION
# =========================================================

def collect_article(url):

    # The complete article-collection pipeline is protected so that
    # one broken website can never terminate the full dataset run.
    try:
        return _collect_article_safe(url)
    except Exception as e:
        print(
            f"  Unexpected collection error: "
            f"{type(e).__name__}: {e}"
        )
        return None


def _collect_article_safe(url):

    # Normalize first
    normalized_url = normalize_url(url)

    # IMPORTANT:
    # Missing URLs are simply marked as failed.
    # This prevents the NoneType.startswith() crash.
    if normalized_url is None:

        return None

    # -----------------------------------------------------
    # HTTPS - NEWSPAPER
    # -----------------------------------------------------

    result = extract_with_newspaper(
        normalized_url
    )

    if result:

        result["retrieved_url"] = (
            normalized_url
        )

        return result

    # -----------------------------------------------------
    # HTTPS - TRAFILATURA
    # -----------------------------------------------------

    result = extract_with_trafilatura(
        normalized_url
    )

    if result:

        result["retrieved_url"] = (
            normalized_url
        )

        return result

    # -----------------------------------------------------
    # HTTPS - BEAUTIFULSOUP
    # -----------------------------------------------------

    result = extract_with_beautifulsoup(
        normalized_url
    )

    if result:

        result["retrieved_url"] = (
            normalized_url
        )

        return result

    # -----------------------------------------------------
    # HTTP FALLBACK
    # -----------------------------------------------------

    if normalized_url.startswith(
        "https://"
    ):

        http_url = normalized_url.replace(
            "https://",
            "http://",
            1
        )

        # Newspaper
        result = extract_with_newspaper(
            http_url
        )

        if result:

            result["retrieved_url"] = (
                http_url
            )

            return result

        # Trafilatura
        result = extract_with_trafilatura(
            http_url
        )

        if result:

            result["retrieved_url"] = (
                http_url
            )

            return result

        # BeautifulSoup
        result = extract_with_beautifulsoup(
            http_url
        )

        if result:

            result["retrieved_url"] = (
                http_url
            )

            return result

    # -----------------------------------------------------
    # WAYBACK FALLBACK
    # -----------------------------------------------------

    print(
        "  Trying Wayback..."
    )

    archive_url = get_wayback_url(
        normalized_url
    )

    if archive_url:

        # Wayback + Trafilatura
        result = extract_with_trafilatura(
            archive_url
        )

        if result:

            result["retrieved_url"] = (
                archive_url
            )

            result["method"] = (
                "wayback_trafilatura"
            )

            return result

        # Wayback + Newspaper
        result = extract_with_newspaper(
            archive_url
        )

        if result:

            result["retrieved_url"] = (
                archive_url
            )

            result["method"] = (
                "wayback_newspaper"
            )

            return result

        # Wayback + BeautifulSoup
        result = extract_with_beautifulsoup(
            archive_url
        )

        if result:

            result["retrieved_url"] = (
                archive_url
            )

            result["method"] = (
                "wayback_beautifulsoup"
            )

            return result

    return None


# =========================================================
# WORKER: PROCESS ONE ARTICLE
# =========================================================

def process_one_row(row):
    """
    Process exactly one original dataframe row.

    Important:
    - The original row fields are preserved.
    - Article extraction still uses collect_article().
    - No labels or article content are modified.
    - Any unexpected error becomes a failed record instead of
      terminating the complete collection.
    """

    record = row.to_dict()

    try:

        result = collect_article(
            row["news_url"]
        )

        if result:

            record["text"] = result["text"]
            record["article_title"] = result["title"]
            record["publish_date"] = result["publish_date"]
            record["retrieved_url"] = result["retrieved_url"]
            record["retrieval_method"] = result["method"]
            record["retrieval_status"] = "success"

        else:

            record["text"] = ""
            record["article_title"] = ""
            record["publish_date"] = ""
            record["retrieved_url"] = ""
            record["retrieval_method"] = ""
            record["retrieval_status"] = "failed"

            if normalize_url(
                row["news_url"]
            ) is None:

                print(
                    f"ID {record['id']}: missing URL"
                )

        # Small per-worker pause to avoid hammering websites.
        if DELAY_SECONDS > 0:
            time.sleep(
                DELAY_SECONDS
            )

        return record

    except Exception as e:

        print(
            f"ID {record.get('id')}: "
            f"unexpected worker error "
            f"{type(e).__name__}: {e}"
        )

        record["text"] = ""
        record["article_title"] = ""
        record["publish_date"] = ""
        record["retrieved_url"] = ""
        record["retrieval_method"] = ""
        record["retrieval_status"] = "failed"

        return record


# =========================================================
# CHECKPOINT: LOAD
# =========================================================

def load_checkpoint():

    checkpoint_path = Path(
        CHECKPOINT_FILE
    )

    # No checkpoint yet
    if not checkpoint_path.exists():

        return None

    try:

        checkpoint = pd.read_csv(
            CHECKPOINT_FILE
        )

        if "id" not in checkpoint.columns:
            print(
                "Checkpoint is missing the 'id' column. "
                "Starting without it."
            )
            return None

        # Keep the newest record for each article ID.
        checkpoint["id"] = checkpoint["id"].astype(str)
        checkpoint = checkpoint.drop_duplicates(
            subset=["id"],
            keep="last"
        )

        print(
            "Checkpoint found."
        )

        print(
            "Already processed:",
            len(checkpoint)
        )

        return checkpoint

    except Exception as e:

        print(
            "Could not load checkpoint:"
        )

        print(e)

        return None


# =========================================================
# CHECKPOINT: SAVE
# =========================================================

def save_checkpoint(results):

    if not results:

        return

    checkpoint_df = pd.DataFrame(
        results
    )

    # Make sure directory exists
    Path(
        CHECKPOINT_FILE
    ).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove duplicate IDs before writing.
    if "id" in checkpoint_df.columns:
        checkpoint_df["id"] = checkpoint_df["id"].astype(str)
        checkpoint_df = checkpoint_df.drop_duplicates(
            subset=["id"],
            keep="last"
        )

    # Atomic writes: write a temporary file first, then replace the
    # previous checkpoint/output. This greatly reduces corruption risk
    # if the program is interrupted during a CSV write.
    checkpoint_path = Path(CHECKPOINT_FILE)
    output_path = Path(OUTPUT_FILE)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_tmp = checkpoint_path.with_suffix(".tmp.csv")
    output_tmp = output_path.with_suffix(".tmp.csv")

    checkpoint_df.to_csv(
        checkpoint_tmp,
        index=False
    )
    checkpoint_tmp.replace(checkpoint_path)

    checkpoint_df.to_csv(
        output_tmp,
        index=False
    )
    output_tmp.replace(output_path)


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 80)

    print(
        "FAKENEWSNET ARTICLE COLLECTION"
    )

    print("=" * 80)

    print()

    # -----------------------------------------------------
    # LOAD ORIGINAL DATASET
    # -----------------------------------------------------

    print(
        "Loading dataset..."
    )

    df = pd.read_csv(
        INPUT_FILE
    )

    print(
        "Total records:",
        len(df)
    )

    print()

    # -----------------------------------------------------
    # LOAD CHECKPOINT
    # -----------------------------------------------------

    checkpoint = load_checkpoint()

    if checkpoint is not None:

        processed_ids = set(
            checkpoint["id"]
            .astype(str)
        )

        results = checkpoint.to_dict(
            "records"
        )

        print(
            "Resuming collection..."
        )

        print(
            "Processed:",
            len(results)
        )

    else:

        processed_ids = set()

        results = []

        print(
            "No checkpoint found."
        )

        print(
            "Starting from the beginning."
        )

    print()

    # -----------------------------------------------------
    # COUNT EXISTING RESULTS
    # -----------------------------------------------------

    success = sum(
        1
        for r in results
        if r.get(
            "retrieval_status"
        ) == "success"
    )

    failed = sum(
        1
        for r in results
        if r.get(
            "retrieval_status"
        ) == "failed"
    )

    total_processed = len(
        processed_ids
    )

    # -----------------------------------------------------
    # PREPARE REMAINING ARTICLES
    # -----------------------------------------------------

    df["id"] = df["id"].astype(str)

    remaining_df = df[
        ~df["id"].isin(processed_ids)
    ].copy()

    print(
        "Remaining articles:",
        len(remaining_df)
    )

    print(
        "Workers:",
        MAX_WORKERS
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print()

    # -----------------------------------------------------
    # PROCESS ARTICLES IN SMALL PARALLEL BATCHES
    # -----------------------------------------------------

    completed_since_save = 0
    interrupted = False
    start_time = time.time()

    executor = ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    )

    try:

        for batch_start in range(
            0,
            len(remaining_df),
            BATCH_SIZE
        ):

            batch = remaining_df.iloc[
                batch_start:
                batch_start + BATCH_SIZE
            ]

            future_to_row = {}

            for _, row in batch.iterrows():

                future = executor.submit(
                    process_one_row,
                    row
                )

                future_to_row[future] = row

            for future in as_completed(
                future_to_row
            ):

                row = future_to_row[future]

                article_id = str(
                    row["id"]
                )

                try:

                    record = future.result()

                except Exception as e:

                    # This is an extra safety net. process_one_row already
                    # catches collection errors, but a worker-level error
                    # should still never stop the complete run.
                    record = row.to_dict()

                    record["text"] = ""
                    record["article_title"] = ""
                    record["publish_date"] = ""
                    record["retrieved_url"] = ""
                    record["retrieval_method"] = ""
                    record["retrieval_status"] = "failed"

                    print(
                        f"[WORKER ERROR] "
                        f"ID {article_id}: "
                        f"{type(e).__name__}: {e}"
                    )

                results.append(record)

                processed_ids.add(
                    article_id
                )

                total_processed += 1
                completed_since_save += 1

                if record.get(
                    "retrieval_status"
                ) == "success":

                    success += 1

                else:

                    failed += 1

                elapsed = time.time() - start_time

                run_completed = (
                    total_processed
                    - len(checkpoint["id"])
                    if checkpoint is not None
                    else total_processed
                )

                # Ignore the first few results when estimating speed.
                # Early network requests can be unusually slow because of
                # DNS/TLS/Wayback setup, which makes an ETA explode.
                if run_completed >= 20 and elapsed > 0:

                    rate = (
                        run_completed / elapsed
                    )

                    remaining = (
                        len(df) - total_processed
                    )

                    eta_minutes = (
                        remaining / rate / 60
                    )

                    if eta_minutes < 1:
                        eta_text = "<1 min"
                    elif eta_minutes < 60:
                        eta_text = f"{eta_minutes:.1f} min"
                    else:
                        hours = eta_minutes / 60
                        eta_text = f"{hours:.1f} hr"

                else:

                    eta_text = "calculating..."

                print(
                    f"[{total_processed}/{len(df)}] "
                    f"{article_id} | "
                    f"{record.get('retrieval_status', 'failed').upper()} | "
                    f"success={success} "
                    f"failed={failed} | "
                    f"ETA={eta_text}"
                )

                # Save periodically.
                if (
                    completed_since_save
                    >= SAVE_EVERY
                ):

                    save_checkpoint(
                        results
                    )

                    completed_since_save = 0

                    print()
                    print(
                        "CHECKPOINT SAVED"
                    )
                    print(
                        "Processed:",
                        total_processed,
                        "/",
                        len(df)
                    )
                    print(
                        "Successful:",
                        success
                    )
                    print(
                        "Failed:",
                        failed
                    )
                    print()

            # Save after every batch as an additional safety point.
            if completed_since_save > 0:

                save_checkpoint(
                    results
                )

                completed_since_save = 0

                print(
                    f"Batch checkpoint saved. "
                    f"Processed {total_processed}/{len(df)}."
                )

    except KeyboardInterrupt:

        interrupted = True

        print()
        print(
            "=" * 80
        )
        print(
            "STOP REQUEST RECEIVED"
        )
        print(
            "Saving completed articles before stopping..."
        )

        # Save every completed future that has already reached results.
        save_checkpoint(
            results
        )

        print(
            "Checkpoint saved safely."
        )

        print(
            "You can restart the same script later."
        )

        print(
            "Already completed IDs will be skipped."
        )

        executor.shutdown(
            wait=False,
            cancel_futures=True
        )

        return

    finally:

        if not interrupted:

            executor.shutdown(
                wait=True
            )

    # -----------------------------------------------------
    # FINAL SAVE
    # -----------------------------------------------------

    save_checkpoint(
        results
    )

    # -----------------------------------------------------
    # FINAL REPORT
    # -----------------------------------------------------

    print()

    print("=" * 80)

    print(
        "ARTICLE COLLECTION COMPLETE"
    )

    print("=" * 80)

    print()

    print(
        "Total records:",
        len(df)
    )

    print(
        "Successful:",
        success
    )

    print(
        "Failed:",
        failed
    )

    print(
        "Success rate:",
        round(
            success / len(df) * 100,
            2
        ),
        "%"
    )

    print()

    print(
        "Main output:"
    )

    print(
        OUTPUT_FILE
    )

    print()

    print(
        "Checkpoint:"
    )

    print(
        CHECKPOINT_FILE
    )


# =========================================================
# START PROGRAM
# =========================================================

if __name__ == "__main__":

    main()