import pandas as pd

INPUT_FILE = "data/processed/articles_with_text.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("COLLECTED DATASET QUALITY CHECK")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nDuplicate IDs:")
print(df["id"].duplicated().sum())

print("\nMissing URLs:")
print(df["news_url"].isna().sum())

print("\nMissing article text:")
print(df["text"].isna().sum())

text = df["text"].fillna("").astype(str)

print("\nArticles with text:")
print((text.str.len() > 0).sum())

print("\nArticles with >= 200 characters:")
print((text.str.len() >= 200).sum())

print("\nText length statistics:")
print(text.str.len().describe())

print("\nRetrieval status:")
print(df["retrieval_status"].value_counts(dropna=False))

print("\nRetrieval method:")
print(df["retrieval_method"].value_counts(dropna=False))

print("\nMissing publication dates:")
print(df["publish_date"].isna().sum())

print("\nDataset:")
print(df["dataset"].value_counts())

print("\nLabels:")
print(df["label"].value_counts())

print("\n" + "=" * 60)
print("CHECK COMPLETE")
print("=" * 60)