from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.evidence_fusion_model import BertEvidenceSourceFusionClassifier
from train_evidence_fusion import EvidenceFusionDataset


MODEL_NAME = "bert-base-uncased"

VAL_PATH = Path("data/processed/splits/validation.csv")
SOURCE_FEATURE_PATH = Path("data/processed/source_features_numeric.csv")

EVIDENCE_DIR = Path("data/processed/evidence_article_features")

VAL_EVIDENCE_PATH = EVIDENCE_DIR / "validation_evidence_vectors.npy"
VAL_CONF_PATH = EVIDENCE_DIR / "validation_confidence_raw.npy"

CHECKPOINT_DIR = Path("checkpoints/evidence_fusion_baseline")
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"
SCALER_PATH = CHECKPOINT_DIR / "confidence_scaler.json"

BATCH_SIZE = 2
MAX_LENGTH = 256


@torch.no_grad()
def evaluate_group(model, loader, device):
    model.eval()

    labels_all = []
    predictions_all = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        evidence_embedding = batch["evidence_embedding"].to(device)
        source_features = batch["source_features"].to(device)
        confidence_features = batch["confidence_features"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            evidence_embedding=evidence_embedding,
            source_features=source_features,
            confidence_features=confidence_features,
        )

        predictions = outputs["logits"].argmax(dim=1)

        labels_all.extend(labels.cpu().numpy())
        predictions_all.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(labels_all, predictions_all)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        labels_all,
        predictions_all,
        labels=[0, 1],
    )

    return {
        "n": len(labels_all),
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": cm,
    }


def print_metrics(name, metrics):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Articles:       {metrics['n']}")
    print(f"Accuracy:       {metrics['accuracy']:.4f}")
    print(f"Macro precision:{metrics['macro_precision']:.4f}")
    print(f"Macro recall:   {metrics['macro_recall']:.4f}")
    print(f"Macro F1:       {metrics['macro_f1']:.4f}")

    print("Confusion matrix:")
    print(metrics["confusion_matrix"])


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("EVIDENCE GROUP DIAGNOSTIC")
    print("=" * 65)
    print("Device:", device)

    # --------------------------------------------------------
    # Load validation articles
    # --------------------------------------------------------

    val_df = pd.read_csv(VAL_PATH)
    source_df = pd.read_csv(SOURCE_FEATURE_PATH)

    source_feature_columns = [
        c for c in source_df.columns
        if c != "id"
    ]
    EvidenceFusionDataset.source_feature_columns = source_feature_columns

    # The validation split already contains these features.
    missing = [
        c for c in source_feature_columns
        if c not in val_df.columns
    ]

    if missing:
        raise ValueError(
            f"Validation split missing source features: {missing}"
        )

    if val_df[source_feature_columns].isna().any().any():
        raise ValueError(
            "Validation source features contain NaN values."
        )

    # --------------------------------------------------------
    # Load evidence representations
    # --------------------------------------------------------

    evidence = np.load(VAL_EVIDENCE_PATH)
    confidence_raw = np.load(VAL_CONF_PATH)

    if evidence.shape != (len(val_df), 384):
        raise ValueError(
            f"Unexpected evidence shape: {evidence.shape}"
        )

    if confidence_raw.shape != (len(val_df), 5):
        raise ValueError(
            f"Unexpected confidence shape: {confidence_raw.shape}"
        )

    # --------------------------------------------------------
    # Load TRAINING-only confidence scaler
    # --------------------------------------------------------

    with open(SCALER_PATH, "r", encoding="utf-8") as f:
        scaler_info = json.load(f)

    confidence_mean = np.asarray(
        scaler_info["mean"],
        dtype=np.float32,
    )

    confidence_std = np.asarray(
        scaler_info["std"],
        dtype=np.float32,
    )

    confidence_std[confidence_std < 1e-8] = 1.0

    confidence = (
        confidence_raw - confidence_mean
    ) / confidence_std

    # --------------------------------------------------------
    # Identify evidence groups
    # --------------------------------------------------------

    evidence_available = confidence_raw[:, 3] > 0

    available_count = int(evidence_available.sum())
    unavailable_count = int((~evidence_available).sum())

    print("\nEvidence groups:")
    print(
        f"Available:    {available_count} / {len(val_df)} "
        f"({100 * available_count / len(val_df):.2f}%)"
    )
    print(
        f"No evidence:  {unavailable_count} / {len(val_df)} "
        f"({100 * unavailable_count / len(val_df):.2f}%)"
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\nLoading best checkpoint...")

    model = BertEvidenceSourceFusionClassifier(
        model_name=MODEL_NAME,
        source_feature_dim=12,
        confidence_feature_dim=5,
    )

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print(
        "Checkpoint epoch:",
        checkpoint.get("epoch")
    )

    print(
        "Checkpoint validation macro-F1:",
        f"{checkpoint.get('val_macro_f1', -1):.4f}"
    )

    # --------------------------------------------------------
    # Evaluate each group
    # --------------------------------------------------------

    group_masks = {
        "ALL VALIDATION ARTICLES": np.ones(
            len(val_df),
            dtype=bool,
        ),
        "EVIDENCE AVAILABLE (score >= -4)": evidence_available,
        "NO EVIDENCE (score < -4)": ~evidence_available,
    }

    results = {}

    for group_name, mask in group_masks.items():

        group_df = val_df.loc[mask].reset_index(drop=True)

        group_evidence = evidence[mask]
        group_confidence = confidence[mask]

        dataset = EvidenceFusionDataset(
            dataframe=group_df,
            tokenizer=tokenizer,
            evidence_vectors=group_evidence,
            confidence_features=group_confidence,
            max_length=MAX_LENGTH,
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

        metrics = evaluate_group(
            model,
            loader,
            device,
        )

        results[group_name] = metrics

        print_metrics(
            group_name,
            metrics,
        )

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 65)
    print("Test set was NOT used.")
