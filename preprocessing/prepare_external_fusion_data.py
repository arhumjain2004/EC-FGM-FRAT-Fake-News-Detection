
from pathlib import Path
import pandas as pd
import numpy as np
import tldextract

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "external" / "cross_dataset_eval"
OUTPUT_DIR = ROOT / "results" / "external_fusion_eval"

FEATURE_COLUMNS = [
    "https",
    "publication_date_present",
    "references_present",
    "author_present_found",
    "author_present_not_found",
    "author_present_unknown",
    "source_type_fact_check",
    "source_type_forum",
    "source_type_news",
    "source_type_other",
    "source_type_social",
    "source_type_unknown",
]

NEWS_DOMAINS = {
    "cnn.com", "bbc.com", "bbc.co.uk", "nytimes.com",
    "washingtonpost.com", "foxnews.com", "nbcnews.com",
    "cbsnews.com", "abcnews.go.com", "reuters.com",
    "apnews.com", "usatoday.com", "npr.org",
    "theguardian.com", "politico.com", "huffpost.com",
    "buzzfeed.com", "newsweek.com", "time.com",
}
FACTCHECK_DOMAINS = {
    "politifact.com", "snopes.com", "factcheck.org",
    "fullfact.org",
}
SOCIAL_DOMAINS = {
    "facebook.com", "twitter.com", "x.com", "youtube.com",
    "instagram.com", "tiktok.com", "reddit.com",
}


def get_domain(url):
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
            return result.domain + "." + result.suffix
        return ""
    except Exception:
        return ""


def source_type(domain):
    # Keep the same coarse categories, matching parent domains too.
    if not domain:
        return "unknown"

    domain = domain.lower().strip().removeprefix("www.")

    def matches_domain(domain_set):
        return any(
            domain == base or domain.endswith("." + base)
            for base in domain_set
        )

    if matches_domain(NEWS_DOMAINS):
        return "news"
    if matches_domain(FACTCHECK_DOMAINS):
        return "fact_check"
    if matches_domain(SOCIAL_DOMAINS):
        return "social"
    if "forum" in domain or domain == "quora.com" or domain.endswith(".quora.com"):
        return "forum"

    return "other"
def make_features(df, url_col, publisher_col, text_col, dataset_name):
    n = len(df)
    features = pd.DataFrame(index=df.index)

    urls = df[url_col].fillna("").astype(str) if url_col else pd.Series("", index=df.index)
    publishers = (
        df[publisher_col].fillna("").astype(str)
        if publisher_col else pd.Series("", index=df.index)
    )
    texts = df[text_col].fillna("").astype(str)

    domains = urls.map(get_domain)

    # Metadata availability is not the same as a negative credibility signal.
    features["https"] = urls.map(
        lambda u: int(str(u).strip().lower().startswith("https://"))
    )
    features["publication_date_present"] = 0
    features["references_present"] = texts.map(
        lambda t: int(bool(__import__("re").search(
            r"\b(references|sources|citations|bibliography|according to|reported by|source:)\b",
            t, flags=__import__("re").IGNORECASE
        )))
    )

    # These datasets do not provide verified author-presence annotations.
    features["author_present_found"] = 0
    features["author_present_not_found"] = 0
    features["author_present_unknown"] = 1

    # Use URL domain first; publisher is a fallback only when URL is absent.
    domain_for_type = domains.where(domains.ne(""), publishers.str.lower().str.strip())
    types = domain_for_type.map(source_type)

    for category in [
        "fact_check", "forum", "news", "other", "social", "unknown"
    ]:
        features[f"source_type_{category}"] = (
            types.eq(category).astype("int8")
        )

    features = features[FEATURE_COLUMNS].astype("float32")

    if list(features.columns) != FEATURE_COLUMNS:
        raise ValueError("Source feature order mismatch.")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Non-finite source features generated.")

    return features, domains


def prepare_welfake():
    path = INPUT_DIR / "welfake_standardized.csv"
    df = pd.read_csv(path, encoding="utf-8-sig").fillna("")

    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().ne("")].copy()

    # Source file: 0=REAL, 1=FAKE; model convention: 0=FAKE, 1=REAL.
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected WELFake labels.")
    df["label"] = df["label"].map({0: 1, 1: 0}).astype(int)

    df["external_id"] = "welfake_" + df["id"].astype(str)
    df["dataset"] = "WELFake"
    # Current WELFake file has no populated source/date metadata.
    features, domains = make_features(
        df, None, None, "text", "WELFake"
    )
    df["domain"] = domains
    return df[["external_id", "text", "label", "dataset", "domain"]], features


def prepare_buzzfeed():
    path = INPUT_DIR / "buzzfeed_webis_test_clean.csv"
    df = pd.read_csv(path, encoding="utf-8-sig").fillna("")

    df["text"] = df["article_text"].astype(str)
    df = df[df["text"].str.strip().ne("")].copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected BuzzFeed labels.")

    df["external_id"] = "buzzfeed_" + df["article_id"].astype(str)
    df["dataset"] = "BuzzFeed_Webis"

    features, domains = make_features(
        df, "article_url", "publisher", "text", "BuzzFeed_Webis"
    )
    df["domain"] = domains
    return df[["external_id", "text", "label", "dataset", "domain"]], features


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "welfake": prepare_welfake(),
        "buzzfeed": prepare_buzzfeed(),
    }

    for name, (articles, features) in datasets.items():
        if len(articles) != len(features):
            raise ValueError(f"{name}: article/feature row mismatch.")
        if articles["external_id"].duplicated().any():
            raise ValueError(f"{name}: duplicate external IDs.")

        articles_path = OUTPUT_DIR / f"{name}_articles.csv"
        features_path = OUTPUT_DIR / f"{name}_source_features.csv"

        articles.to_csv(articles_path, index=False, encoding="utf-8-sig")
        out_features = features.copy()
        out_features.insert(0, "external_id", articles["external_id"].to_numpy())
        out_features.to_csv(features_path, index=False, encoding="utf-8-sig")

        print(f"\n{name}: {len(articles):,} articles")
        print("Label counts (0=FAKE, 1=REAL):")
        print(articles["label"].value_counts().sort_index().to_dict())
        print("Feature file:", features_path)
        print("Article file:", articles_path)

    print("\nImportant limitations:")
    print("- WELFake source and publication-date metadata are unavailable.")
    print("- Author status is marked unknown for both datasets.")
    print("- references_present is a text-based heuristic, not verified citations.")
    print("- Source-type categories are coarse domain heuristics, not credibility scores.")
    print("- BuzzFeed orientation/veracity fields are deliberately excluded.")


if __name__ == "__main__":
    main()
