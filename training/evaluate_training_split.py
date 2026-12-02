
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.evidence_fusion_model import BertEvidenceSourceFusionClassifier

TRAIN_PATH = PROJECT_ROOT / "data/processed/splits/train.csv"
FEATURE_DIR = PROJECT_ROOT / "data/processed/evidence_article_features"
MANIFEST_PATH = FEATURE_DIR / "train_manifest.csv"
VECTORS_PATH = FEATURE_DIR / "train_evidence_vectors.npy"
CONFIDENCE_PATH = FEATURE_DIR / "train_confidence_raw.npy"

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 2

SOURCE_COLUMNS = [
    "https", "publication_date_present", "references_present",
    "author_present_found", "author_present_not_found",
    "author_present_unknown", "source_type_fact_check",
    "source_type_forum", "source_type_news", "source_type_other",
    "source_type_social", "source_type_unknown",
]

# Baseline only
MODELS = [
    ("evidence_fusion_baseline", "Baseline fusion"),
]


class TrainingDataset(Dataset):
    def __init__(self, df, tokenizer, vectors, confidence, source):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.vectors = vectors
        self.confidence = confidence
        self.source = source

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encoded = self.tokenizer(
            str(row["text"]),
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "evidence_embedding": torch.tensor(
                self.vectors[idx], dtype=torch.float32
            ),
            "source_features": torch.tensor(
                self.source[idx], dtype=torch.float32
            ),
            "confidence_features": torch.tensor(
                self.confidence[idx], dtype=torch.float32
            ),
            "labels": torch.tensor(int(row["label"]), dtype=torch.long),
        }


def main():
    df = pd.read_csv(TRAIN_PATH).reset_index(drop=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    ids = df["id"].astype(str).tolist()
    manifest_ids = manifest["article_id"].astype(str).tolist()
    if ids != manifest_ids:
        raise ValueError("Training CSV and manifest ID order mismatch.")

    labels = df["label"].astype(int).to_numpy()
    if not np.array_equal(labels, manifest["label"].astype(int).to_numpy()):
        raise ValueError("Training CSV and manifest labels mismatch.")

    vectors = np.load(VECTORS_PATH)
    confidence_raw = np.load(CONFIDENCE_PATH)

    if vectors.shape != (len(df), 384):
        raise ValueError(f"Unexpected evidence shape: {vectors.shape}")
    if confidence_raw.shape != (len(df), 5):
        raise ValueError(f"Unexpected confidence shape: {confidence_raw.shape}")

    missing = [c for c in SOURCE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing source columns: {missing}")

    source = df[SOURCE_COLUMNS].to_numpy(dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Training examples:", len(df))
    print("Label counts:", pd.Series(labels).value_counts().sort_index().to_dict())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for model_dir, display_name in MODELS:
        model_path = PROJECT_ROOT / "checkpoints" / model_dir / "best_model.pt"
        scaler_path = PROJECT_ROOT / "checkpoints" / model_dir / "confidence_scaler.json"

        if not model_path.exists():
            raise FileNotFoundError(model_path)
        if not scaler_path.exists():
            raise FileNotFoundError(scaler_path)

        scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)

        if mean.shape != (5,) or std.shape != (5,):
            raise ValueError(f"Invalid scaler shape for {model_dir}")

        std[std < 1e-8] = 1.0
        confidence = (confidence_raw - mean) / std

        dataset = TrainingDataset(df, tokenizer, vectors, confidence, source)
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        model = BertEvidenceSourceFusionClassifier(
            model_name=MODEL_NAME,
            source_feature_dim=12,
            confidence_feature_dim=5,
        )

        checkpoint = torch.load(
            model_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        predictions = []

        with torch.no_grad():
            for batch in loader:
                output = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    evidence_embedding=batch["evidence_embedding"].to(device),
                    source_features=batch["source_features"].to(device),
                    confidence_features=batch["confidence_features"].to(device),
                )
                logits = output["logits"] if isinstance(output, dict) else output
                predictions.extend(
                    logits.argmax(dim=1).cpu().numpy().tolist()
                )

        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, labels=[0, 1], zero_division=0
        )
        cm = confusion_matrix(labels, predictions, labels=[0, 1])

        print("\n" + "=" * 60)
        print(display_name)
        print("Checkpoint:", model_path)
        print(f"Accuracy: {accuracy_score(labels, predictions):.4f}")
        print(f"Macro-F1: {np.mean(f1):.4f}")
        print(
            f"FAKE (0): precision={precision[0]:.4f}, "
            f"recall={recall[0]:.4f}, F1={f1[0]:.4f}, "
            f"support={support[0]}"
        )
        print(
            f"REAL (1): precision={precision[1]:.4f}, "
            f"recall={recall[1]:.4f}, F1={f1[1]:.4f}, "
            f"support={support[1]}"
        )
        print("Confusion matrix [[FAKE→FAKE, FAKE→REAL],")
        print("                   [REAL→FAKE, REAL→REAL]]:")
        print(cm)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
