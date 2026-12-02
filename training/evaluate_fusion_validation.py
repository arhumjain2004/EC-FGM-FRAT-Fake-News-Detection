"""Evaluate the saved BERT + source-feature fusion checkpoint on the validation set.

Run from the project root:
    python -m training.evaluate_fusion_validation

This script does not train, tune, or select checkpoints. It evaluates the
saved checkpoint on the validation split.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from models.fusion_model import BertSourceFusionClassifier

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
FEATURE_FILE = ROOT / "data" / "processed" / "source_features_numeric.csv"
MANIFEST = ROOT / "data" / "processed" / "source_feature_columns.txt"
CHECKPOINT = ROOT / "checkpoints" / "fusion_baseline_best.pt"
RESULT_DIR = ROOT / "results"
PREDICTIONS_FILE = RESULT_DIR / "fusion_baseline_validation_predictions.csv"
METRICS_FILE = RESULT_DIR / "fusion_baseline_validation_metrics.json"

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 2
NUM_WORKERS = 0
USE_AMP = True
LABEL_NAMES = ["FAKE", "REAL"]  # label 0 = fake, label 1 = real


class ValidationArticleDataset(Dataset):
    def __init__(self, frame, tokenizer, text_col, feature_cols):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.texts = self.frame[text_col].fillna("").astype(str).tolist()
        if any(not text.strip() for text in self.texts):
            raise ValueError("Validation split contains empty article text.")
        labels = pd.to_numeric(self.frame["label"], errors="coerce")
        if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
            raise ValueError("Validation labels must be binary 0/1.")
        self.labels = labels.astype("int64").to_numpy()
        self.features = self.frame[feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(self.features).all():
            raise ValueError("Validation source features contain missing/non-finite values.")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        row = self.frame.iloc[index]
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "source_features": torch.tensor(self.features[index], dtype=torch.float32),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
            "id": str(row["id"]),
        }


def load_validation_data(tokenizer):
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Missing numeric feature table: {FEATURE_FILE}")
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing feature manifest: {MANIFEST}")
    validation_path = SPLIT_DIR / "validation.csv"
    if not validation_path.exists():
        raise FileNotFoundError(f"Missing validation split: {validation_path}")

    features = pd.read_csv(FEATURE_FILE)
    if "id" not in features.columns:
        raise ValueError("Numeric feature table must contain an 'id' column.")
    feature_cols = [
        line.strip()
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not feature_cols or any(col not in features.columns for col in feature_cols):
        raise ValueError("Feature manifest and numeric feature table do not match.")
    features = features[["id"] + feature_cols].copy()
    features["id"] = features["id"].astype(str)
    if features["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in numeric source feature table.")
    for col in feature_cols:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    validation = pd.read_csv(validation_path)
    if not {"id", "label"}.issubset(validation.columns):
        raise ValueError("Validation split must contain 'id' and 'label'.")
    text_col = next((col for col in ("text", "article_text", "content") if col in validation.columns), None)
    if text_col is None:
        raise ValueError("No article text column found in validation split.")
    validation["id"] = validation["id"].astype(str)
    if validation["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in validation split.")
    # Remove any same-named feature columns before joining to avoid suffixes.
    validation = validation.drop(columns=[col for col in feature_cols if col in validation.columns])
    validation = validation.merge(features, on="id", how="left", validate="one_to_one", indicator=True)
    unmatched = int((validation["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} validation records have no matching source features.")
    validation = validation.drop(columns="_merge")
    dataset = ValidationArticleDataset(validation, tokenizer, text_col, feature_cols)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    return validation, loader, feature_cols


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {CHECKPOINT}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(USE_AMP and device.type == "cuda")
    print(f"Device: {device}; AMP: {amp_enabled}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model_name = config.get("model_name", MODEL_NAME)
    max_length = int(config.get("max_length", MAX_LENGTH))
    if max_length != MAX_LENGTH:
        raise ValueError(
            f"Script MAX_LENGTH={MAX_LENGTH} but checkpoint config uses {max_length}. "
            "Set MAX_LENGTH to the checkpoint's value before evaluating."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    validation_frame, loader, feature_cols = load_validation_data(tokenizer)
    expected_cols = config.get("source_feature_columns")
    if expected_cols and list(expected_cols) != feature_cols:
        raise ValueError("Feature column order differs from the saved training configuration.")

    model = BertSourceFusionClassifier(
        model_name=model_name,
        source_feature_dim=len(feature_cols),
        source_hidden_dim=32,
        dropout=0.1,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation records: {len(validation_frame)}; batches: {len(loader)}")
    print("Evaluating validation set; no training or checkpoint selection will occur.")

    all_ids, y_true, y_pred, fake_probs, real_probs = [], [], [], [], []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            source_features = batch["source_features"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = model(input_ids, attention_mask, source_features)
            probabilities = torch.softmax(output["logits"].float(), dim=1)
            predictions = probabilities.argmax(dim=1)

            all_ids.extend(batch["id"])
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
            fake_probs.extend(probabilities[:, 0].cpu().tolist())
            real_probs.extend(probabilities[:, 1].cpu().tolist())

            if batch_index % 100 == 0 or batch_index == len(loader):
                print(f"Evaluated {batch_index}/{len(loader)} validation batches", flush=True)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="macro", zero_division=0
    )
    metrics = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "validation_records": len(y_true),
        "label_mapping": {"0": "FAKE", "1": "REAL"},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix_labels_fake_real": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=LABEL_NAMES,
            output_dict=True,
            zero_division=0,
        ),
        "note": "Validation set evaluated for model assessment; not used for training.",
    }

    predictions = pd.DataFrame({
        "id": all_ids,
        "true_label": y_true,
        "true_class": [LABEL_NAMES[label] for label in y_true],
        "predicted_label": y_pred,
        "predicted_class": [LABEL_NAMES[label] for label in y_pred],
        "prob_fake": fake_probs,
        "prob_real": real_probs,
        "correct": [truth == pred for truth, pred in zip(y_true, y_pred)],
    })
    predictions.to_csv(PREDICTIONS_FILE, index=False)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nVALIDATION RESULTS")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print("Confusion matrix (rows=true [FAKE, REAL], columns=predicted [FAKE, REAL]):")
    print(np.array(metrics["confusion_matrix_labels_fake_real"]))
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=LABEL_NAMES, zero_division=0
    ))
    print(f"Predictions saved: {PREDICTIONS_FILE}")
    print(f"Metrics saved:     {METRICS_FILE}")


if __name__ == "__main__":
    main()
