
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# Input corpus
CORPUS_PATH = Path(
    "data/processed/evidence/multifc_evidence_corpus.csv"
)

# Keep this index separate from the pilot index
OUTPUT_DIR = Path("data/processed/evidence_index/multifc")
INDEX_PATH = OUTPUT_DIR / "multifc_evidence.faiss"
METADATA_PATH = OUTPUT_DIR / "multifc_evidence_metadata.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading evidence corpus...")
    df = pd.read_csv(CORPUS_PATH).fillna("")

    required = {"evidence_id", "ref_id", "text", "char_length"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing corpus columns: {sorted(missing)}")

    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)

    print(f"Evidence passages: {len(df):,}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding device: {device}")

    model = SentenceTransformer(MODEL_NAME, device=device)

    # Encode in batches to manage memory on the 6 GB GPU.
    vectors = model.encode(
        df["text"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    vectors = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)

    print(f"Embedding matrix shape: {vectors.shape}")

    # Inner product on normalized vectors equals cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    if index.ntotal != len(df):
        raise RuntimeError(
            f"Index contains {index.ntotal} vectors, "
            f"but metadata contains {len(df)} rows."
        )

    # Preserve row alignment between index vectors and metadata.
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8-sig")
    faiss.write_index(index, str(INDEX_PATH))

    print("\n=== MultiFC FAISS Index Built ===")
    print(f"Vectors indexed: {index.ntotal:,}")
    print(f"Vector dimension: {vectors.shape[1]}")
    print(f"Index: {INDEX_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print("Claim verdict labels were not used.")
    print("Original corpus and pilot index were not modified.")


if __name__ == "__main__":
    main()