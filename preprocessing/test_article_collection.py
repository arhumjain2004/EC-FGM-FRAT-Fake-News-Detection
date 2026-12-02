import pandas as pd
from newspaper import Article

INPUT_FILE = "data/processed/all_articles.csv"


def normalize_url(url):
    """Add a URL scheme when the dataset does not provide one."""

    url = str(url).strip()

    if not url or url.lower() == "nan":
        return None

    if url.startswith("http://") or url.startswith("https://"):
        return url

    return "https://" + url


df = pd.read_csv(INPUT_FILE)

print("Total articles:", len(df))
print("\nTesting article extraction on first 10 URLs...\n")

success = 0
failed = 0

for i, row in df.head(10).iterrows():

    original_url = str(row["news_url"]).strip()
    url = normalize_url(original_url)

    print("=" * 80)
    print(f"Article {i + 1}")
    print("Original URL:", original_url)
    print("Normalized URL:", url)

    if url is None:
        print("FAILED: Empty URL")
        failed += 1
        continue

    extracted = False

    # Try HTTPS first
    try:
        article = Article(url)
        article.download()
        article.parse()

        text = article.text.strip()

        if text:
            print("SUCCESS")
            print("Title:", article.title)
            print("Characters:", len(text))
            print("Preview:")
            print(text[:300].replace("\n", " "))

            success += 1
            extracted = True

    except Exception as e:
        print("HTTPS failed:", type(e).__name__, str(e)[:150])

    # If HTTPS failed, try HTTP
    if not extracted:

        http_url = url.replace("https://", "http://", 1)

        try:
            article = Article(http_url)
            article.download()
            article.parse()

            text = article.text.strip()

            if text:
                print("SUCCESS with HTTP")
                print("Title:", article.title)
                print("Characters:", len(text))
                print("Preview:")
                print(text[:300].replace("\n", " "))

                success += 1
                extracted = True

        except Exception as e:
            print("HTTP failed:", type(e).__name__, str(e)[:150])

    if not extracted:
        print("FAILED: Could not extract article text")
        failed += 1


print("\n" + "=" * 80)
print("TEST COMPLETE")
print("Successful:", success)
print("Failed:", failed)