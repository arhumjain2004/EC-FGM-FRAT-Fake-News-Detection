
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
MANIFEST_PATH = FEATURE_DIR / "buzzfeed_full_manifest.csv"
VECTORS_PATH = FEATURE_DIR / "buzzfeed_full_evidence_vectors.npy"
CONFIDENCE_PATH = FEATURE_DIR / "buzzfeed_full_confidence_raw.npy"
RERANKED_PATH = EVIDENCE_DIR / "buzzfeed_full_evidence_reranked.csv"

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 2
EXPECTED_ARTICLES = 1556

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
    ("evidence_fusion_baseline", "EVIDENCE + SOURCE FUSION"),
    ("evidence_fgm", "FGM + EVIDENCE + SOURCE FUSION"),
]


class ExternalDataset(Dataset):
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
    required_paths = [
        ARTICLES_PATH,
        SOURCE_PATH,
        MANIFEST_PATH,
        VECTORS_PATH,
        CONFIDENCE_PATH,
        RERANKED_PATH,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    articles = pd.read_csv(ARTICLES_PATH).reset_index(drop=True)
    source_df = pd.read_csv(SOURCE_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)
    vectors = np.load(VECTORS_PATH)
    confidence_raw = np.load(CONFIDENCE_PATH)

    if len(articles) != EXPECTED_ARTICLES:
        raise ValueError(
            f"Expected {EXPECTED_ARTICLES} articles, got {len(articles)}"
        )

    article_ids = articles["external_id"].astype(str).tolist()
    manifest_ids = manifest["article_id"].astype(str).tolist()
    source_ids = source_df["external_id"].astype(str).tolist()

    if len(set(article_ids)) != EXPECTED_ARTICLES:
        raise ValueError("Duplicate article IDs in article CSV.")
    if article_ids != manifest_ids:
        raise ValueError("Article/manifest ID order mismatch.")
    if article_ids != source_ids:
        raise ValueError("Article/source-feature ID order mismatch.")

    labels = articles["label"].astype(int).to_numpy()
    if not np.array_equal(labels, manifest["label"].astype(int).to_numpy()):
        raise ValueError("Article/manifest labels mismatch.")

    if vectors.shape != (EXPECTED_ARTICLES, 384):
        raise ValueError(f"Unexpected evidence shape: {vectors.shape}")
    if confidence_raw.shape != (EXPECTED_ARTICLES, 5):
        raise ValueError(
            f"Unexpected confidence shape: {confidence_raw.shape}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite evidence vector values.")
    if not np.isfinite(confidence_raw).all():
        raise ValueError("Non-finite confidence values.")

    missing = [c for c in SOURCE_COLUMNS if c not in source_df.columns]
    if missing:
        raise ValueError(f"Missing source features: {missing}")

    source = source_df[SOURCE_COLUMNS].to_numpy(dtype=np.float32)
    if source.shape != (EXPECTED_ARTICLES, 12):
        raise ValueError(f"Unexpected source feature shape: {source.shape}")
    if not np.isfinite(source).all():
        raise ValueError("Non-finite source features.")

    # Validate candidate-passage coverage and labels.
    reranked = pd.read_csv(RERANKED_PATH)
    required_evidence_columns = {"article_id", "label", "final_rank"}
    missing_evidence_columns = required_evidence_columns - set(reranked.columns)
    if missing_evidence_columns:
        raise ValueError(
            f"Missing reranked evidence columns: {sorted(missing_evidence_columns)}"
        )

    reranked["article_id"] = reranked["article_id"].astype(str)
    counts = reranked.groupby("article_id").size()
    if len(counts) != EXPECTED_ARTICLES or not (counts == 3).all():
        raise ValueError(
            "Expected exactly 3 candidate passages for each of 1,556 articles."
        )
    if set(counts.index) != set(article_ids):
        raise ValueError("Reranked evidence article IDs do not match articles.")

    expected_label_map = dict(zip(article_ids, labels))
    for article_id, group in reranked.groupby("article_id"):
        group_labels = set(pd.to_numeric(group["label"], errors="raise").astype(int))
        if group_labels != {int(expected_label_map[article_id])}:
            raise ValueError(f"Reranked evidence label mismatch: {article_id}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Full-dataset articles:", len(articles))
    print("Label counts:", articles["label"].value_counts().sort_index().to_dict())
    print(
        "WARNING: experimental external evaluation; compatibility of the "
        "external passage embeddings with the original training pipeline "
        "has not been verified."
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    output_dir = BASE / "full_buzzfeed_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []

    for model_dir, display_name in MODELS:
        model_dir_path = PROJECT_ROOT / "checkpoints" / model_dir
        checkpoint_path = model_dir_path / "best_model.pt"
        scaler_path = model_dir_path / "confidence_scaler.json"

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        if not scaler_path.exists():
            raise FileNotFoundError(scaler_path)

        with open(scaler_path, "r", encoding="utf-8") as f:
            scaler = json.load(f)

        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)
        if mean.shape != (5,) or std.shape != (5,):
            raise ValueError(f"{model_dir}: expected five scaler values")
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f"{model_dir}: non-finite scaler values")

        std[std < 1e-8] = 1.0
        confidence = (confidence_raw - mean) / std

        dataset = ExternalDataset(
            articles, tokenizer, vectors, confidence, source
        )
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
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
            for batch_index, batch in enumerate(loader, start=1):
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

                if batch_index % 100 == 0 or batch_index == len(loader):
                    print(
                        f"Evaluated {min(batch_index * BATCH_SIZE, len(articles))}"
                        f"/{len(articles)} articles"
                    )

        probabilities = np.asarray(probabilities, dtype=np.float32)
        predictions = np.asarray(predictions, dtype=int)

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
        print("Per-class precision:", class_p.tolist())
        print("Per-class recall:", class_r.tolist())
        print("Per-class F1:", class_f.tolist())

        prediction_df = pd.DataFrame({
            "article_id": manifest["article_id"],
            "label": labels,
            "prediction": predictions,
            "prob_fake": probabilities[:, 0],
            "prob_real": probabilities[:, 1],
        })
        prediction_df.to_csv(
            output_dir / f"{model_dir}_predictions.csv",
            index=False,
        )

        all_metrics.append({
            "model": model_dir,
            "n_articles": len(labels),
            "fake_support": int(support[0]),
            "real_support": int(support[1]),
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
            "class_precision_fake_real": class_p.tolist(),
            "class_recall_fake_real": class_r.tolist(),
            "class_f1_fake_real": class_f.tolist(),
            "confusion_matrix": cm.tolist(),
            "status": (
                "experimental; external passage embedding compatibility "
                "with the original training pipeline is unverified"
            ),
        })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("\nSaved full-dataset predictions and metrics to:", output_dir)
    print(
        "Interpret results cautiously: external evidence embeddings are "
        "experimental and retrieved passages are not verified evidence."
    )


if __name__ == "__main__":
    main()
