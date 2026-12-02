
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

from models.evidence_fusion_model import (
    BertEvidenceSourceFusionClassifier,
)

BASE = PROJECT_ROOT / "results" / "external_fusion_eval"
FEATURE_DIR = BASE / "evidence_features"
EVIDENCE_DIR = BASE / "evidence"

ARTICLES_PATH = BASE / "buzzfeed_articles.csv"
SOURCE_PATH = BASE / "buzzfeed_source_features.csv"
MANIFEST_PATH = FEATURE_DIR / "buzzfeed_pilot_manifest.csv"
VECTORS_PATH = FEATURE_DIR / "buzzfeed_pilot_evidence_vectors.npy"
CONFIDENCE_PATH = FEATURE_DIR / "buzzfeed_pilot_confidence_raw.npy"
RERANKED_PATH = EVIDENCE_DIR / "buzzfeed_evidence_reranked.csv"

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 2

SOURCE_COLUMNS = [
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

MODELS = [
    (
        "evidence_fusion_baseline",
        "EVIDENCE + SOURCE FUSION",
    ),
    (
        "evidence_fgm",
        "FGM + EVIDENCE + SOURCE FUSION",
    ),
]


class PilotDataset(Dataset):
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
    for path in [
        ARTICLES_PATH, SOURCE_PATH, MANIFEST_PATH,
        VECTORS_PATH, CONFIDENCE_PATH, RERANKED_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    articles = pd.read_csv(ARTICLES_PATH).head(100).reset_index(drop=True)
    source_df = pd.read_csv(SOURCE_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    vectors = np.load(VECTORS_PATH)
    confidence_raw = np.load(CONFIDENCE_PATH)

    if len(articles) != 100:
        raise ValueError(f"Expected 100 pilot articles, got {len(articles)}")

    if articles["external_id"].astype(str).tolist() != (
        manifest["article_id"].astype(str).tolist()
    ):
        raise ValueError("Article/manifest order mismatch")

    source_ids = source_df.head(100)["external_id"].astype(str).tolist()
    if source_ids != manifest["article_id"].astype(str).tolist():
        raise ValueError("Source feature order mismatch")

    if not articles["label"].astype(int).equals(
        manifest["label"].astype(int)
    ):
        raise ValueError("Article/manifest labels mismatch")

    if vectors.shape != (100, 384):
        raise ValueError(f"Unexpected evidence shape: {vectors.shape}")

    if confidence_raw.shape != (100, 5):
        raise ValueError(f"Unexpected confidence shape: {confidence_raw.shape}")

    if not np.isfinite(vectors).all() or not np.isfinite(confidence_raw).all():
        raise ValueError("Non-finite evidence or confidence values")

    missing = [c for c in SOURCE_COLUMNS if c not in source_df.columns]
    if missing:
        raise ValueError(f"Missing source features: {missing}")

    source = source_df.head(100)[SOURCE_COLUMNS].to_numpy(dtype=np.float32)
    if not np.isfinite(source).all():
        raise ValueError("Non-finite source features")

    # Ensure exactly three candidate passages per article.
    reranked = pd.read_csv(RERANKED_PATH)
    counts = reranked.groupby("article_id").size()
    if len(counts) != 100 or not (counts == 3).all():
        raise ValueError("Expected exactly 3 candidate passages for each pilot article")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Pilot articles:", len(articles))
    print("Label counts:", articles["label"].value_counts().sort_index().to_dict())
    print("WARNING: experimental pilot; external passage embedding compatibility is unverified.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    output_dir = BASE / "pilot_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []

    for model_dir, display_name in MODELS:
        model_dir_path = PROJECT_ROOT / "checkpoints" / model_dir
        checkpoint_path = model_dir_path / "best_model.pt"
        scaler_path = model_dir_path / "confidence_scaler.json"

        with open(scaler_path, "r", encoding="utf-8") as f:
            scaler = json.load(f)

        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)

        if mean.shape != (5,) or std.shape != (5,):
            raise ValueError(f"{model_dir}: expected five scaler values")
        std[std < 1e-8] = 1.0
        confidence = (confidence_raw - mean) / std

        dataset = PilotDataset(
            articles, tokenizer, vectors, confidence, source
        )
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE,
            shuffle=False, num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        print("\n" + "=" * 60)
        print(display_name)
        print("Checkpoint:", checkpoint_path)

        model = BertEvidenceSourceFusionClassifier(
            model_name=MODEL_NAME,
            source_feature_dim=12,
            confidence_feature_dim=5,
        )
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        predictions = []
        probabilities = []

        with torch.no_grad():
            for batch in loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    evidence_embedding=batch["evidence_embedding"].to(device),
                    source_features=batch["source_features"].to(device),
                    confidence_features=batch["confidence_features"].to(device),
                )
                probs = torch.softmax(outputs["logits"], dim=1)
                predictions.extend(probs.argmax(dim=1).cpu().tolist())
                probabilities.extend(probs.cpu().tolist())

        labels = articles["label"].astype(int).to_numpy()
        accuracy = accuracy_score(labels, predictions)
        precision, recall, macro_f1, _ = precision_recall_fscore_support(
            labels, predictions, average="macro", zero_division=0
        )
        class_p, class_r, class_f, support = precision_recall_fscore_support(
            labels, predictions, labels=[0, 1], zero_division=0
        )
        cm = confusion_matrix(labels, predictions, labels=[0, 1])

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro precision: {precision:.4f}")
        print(f"Macro recall: {recall:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print("Class order: FAKE (0), REAL (1)")
        print("Confusion matrix:\n", cm)
        print("Class supports:", support.tolist())

        safe_name = model_dir
        prediction_df = pd.DataFrame({
            "article_id": manifest["article_id"],
            "label": labels,
            "prediction": predictions,
            "prob_fake": np.asarray(probabilities)[:, 0],
            "prob_real": np.asarray(probabilities)[:, 1],
        })
        prediction_df.to_csv(
            output_dir / f"{safe_name}_predictions.csv", index=False
        )

        all_metrics.append({
            "model": model_dir,
            "n_articles": len(labels),
            "fake_support": int(support[0]),
            "real_support": int(support[1]),
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": macro_f1,
            "confusion_matrix": cm.tolist(),
            "status": "experimental; evidence embedding compatibility unverified",
        })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("\nSaved pilot predictions and metrics to:", output_dir)
    print("Do not interpret these pilot results as full-dataset generalization.")


if __name__ == "__main__":
    main()
