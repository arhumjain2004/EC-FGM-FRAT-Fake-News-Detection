from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from models.evidence_fusion_model import BertEvidenceSourceFusionClassifier


MODEL_NAME = "bert-base-uncased"

TEST_PATH = Path("data/processed/splits/test.csv")
SOURCE_FEATURE_PATH = Path("data/processed/source_features_numeric.csv")

EVIDENCE_DIR = Path("data/processed/evidence_article_features")

TEST_EVIDENCE_PATH = EVIDENCE_DIR / "test_evidence_vectors.npy"
TEST_CONF_PATH = EVIDENCE_DIR / "test_confidence_raw.npy"

BASELINE_CHECKPOINT = Path(
    "checkpoints/evidence_fusion_baseline/best_model.pt"
)

FGM_CHECKPOINT = Path(
    "checkpoints/evidence_fgm/best_model.pt"
)

BASELINE_SCALER = Path(
    "checkpoints/evidence_fusion_baseline/confidence_scaler.json"
)

FGM_SCALER = Path(
    "checkpoints/evidence_fgm/confidence_scaler.json"
)

BATCH_SIZE = 2
MAX_LENGTH = 256


class TestDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        dataframe,
        tokenizer,
        evidence_vectors,
        confidence_features,
        source_feature_columns,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.evidence_vectors = evidence_vectors
        self.confidence_features = confidence_features
        self.source_feature_columns = source_feature_columns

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
                self.evidence_vectors[idx],
                dtype=torch.float32,
            ),

            "source_features": torch.tensor(
                row[self.source_feature_columns].to_numpy(
                    dtype=np.float32
                ),
                dtype=torch.float32,
            ),

            "confidence_features": torch.tensor(
                self.confidence_features[idx],
                dtype=torch.float32,
            ),

            "labels": torch.tensor(
                int(row["label"]),
                dtype=torch.long,
            ),
        }


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    all_labels = []
    all_predictions = []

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

        all_labels.extend(labels.cpu().numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1],
    )

    class_precision, class_recall, class_f1, support = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=[0, 1],
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": cm,
        "class_precision": class_precision,
        "class_recall": class_recall,
        "class_f1": class_f1,
        "support": support,
    }


def load_scaler(path):

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mean = np.asarray(
        data["mean"],
        dtype=np.float32,
    )

    std = np.asarray(
        data["std"],
        dtype=np.float32,
    )

    std[std < 1e-8] = 1.0

    return mean, std


def run_model(
    name,
    checkpoint_path,
    scaler_path,
    test_df,
    tokenizer,
    evidence,
    confidence_raw,
    source_feature_columns,
    device,
):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("Checkpoint:", checkpoint_path)

    # --------------------------------------------------------
    # Apply TRAINING scaler only
    # --------------------------------------------------------

    mean, std = load_scaler(scaler_path)

    confidence = (
        confidence_raw - mean
    ) / std

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = TestDataset(
        dataframe=test_df,
        tokenizer=tokenizer,
        evidence_vectors=evidence,
        confidence_features=confidence,
        source_feature_columns=source_feature_columns,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = BertEvidenceSourceFusionClassifier(
        model_name=MODEL_NAME,
        source_feature_dim=12,
        confidence_feature_dim=5,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)

    print(
        "Selected validation epoch:",
        checkpoint.get("epoch"),
    )

    print(
        "Validation macro-F1:",
        f"{checkpoint.get('val_macro_f1', -1):.4f}",
    )

    if "fgm_epsilon" in checkpoint:
        print(
            "FGM epsilon:",
            checkpoint["fgm_epsilon"],
        )

    metrics = evaluate(
        model,
        loader,
        device,
    )

    print("\nTEST RESULTS")
    print("-" * 70)

    print(
        f"Accuracy:        {metrics['accuracy']:.4f}"
    )

    print(
        f"Macro precision: {metrics['macro_precision']:.4f}"
    )

    print(
        f"Macro recall:    {metrics['macro_recall']:.4f}"
    )

    print(
        f"Macro F1:        {metrics['macro_f1']:.4f}"
    )

    print("\nClass-level results:")

    print(
        f"FAKE  (0) - "
        f"Precision: {metrics['class_precision'][0]:.4f}, "
        f"Recall: {metrics['class_recall'][0]:.4f}, "
        f"F1: {metrics['class_f1'][0]:.4f}, "
        f"Support: {metrics['support'][0]}"
    )

    print(
        f"REAL  (1) - "
        f"Precision: {metrics['class_precision'][1]:.4f}, "
        f"Recall: {metrics['class_recall'][1]:.4f}, "
        f"F1: {metrics['class_f1'][1]:.4f}, "
        f"Support: {metrics['support'][1]}"
    )

    print("\nConfusion matrix:")
    print(metrics["confusion_matrix"])

    return metrics


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 70)

    print("Device:", device)

    # --------------------------------------------------------
    # Load test split
    # --------------------------------------------------------

    test_df = pd.read_csv(TEST_PATH)

    print(
        "Test articles:",
        len(test_df),
    )

    # --------------------------------------------------------
    # Source features
    # --------------------------------------------------------

    source_df = pd.read_csv(
        SOURCE_FEATURE_PATH
    )

    source_feature_columns = [
        c for c in source_df.columns
        if c != "id"
    ]

    if len(source_feature_columns) != 12:
        raise ValueError(
            f"Expected 12 source features, "
            f"found {len(source_feature_columns)}"
        )

    missing = [
        c for c in source_feature_columns
        if c not in test_df.columns
    ]

    if missing:
        raise ValueError(
            f"Test split missing source features: {missing}"
        )

    if test_df[source_feature_columns].isna().any().any():
        raise ValueError(
            "Test source features contain NaN values."
        )

    # --------------------------------------------------------
    # Test evidence
    # --------------------------------------------------------

    evidence = np.load(
        TEST_EVIDENCE_PATH
    )

    confidence_raw = np.load(
        TEST_CONF_PATH
    )

    print(
        "Test evidence:",
        evidence.shape,
    )

    print(
        "Test confidence:",
        confidence_raw.shape,
    )

    if evidence.shape != (
        len(test_df),
        384,
    ):
        raise ValueError(
            f"Unexpected test evidence shape: "
            f"{evidence.shape}"
        )

    if confidence_raw.shape != (
        len(test_df),
        5,
    ):
        raise ValueError(
            f"Unexpected test confidence shape: "
            f"{confidence_raw.shape}"
        )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # --------------------------------------------------------
    # Evaluate baseline
    # --------------------------------------------------------

    baseline_metrics = run_model(
        name="EVIDENCE + SOURCE FUSION",
        checkpoint_path=BASELINE_CHECKPOINT,
        scaler_path=BASELINE_SCALER,
        test_df=test_df,
        tokenizer=tokenizer,
        evidence=evidence,
        confidence_raw=confidence_raw,
        source_feature_columns=source_feature_columns,
        device=device,
    )

    # --------------------------------------------------------
    # Evaluate FGM
    # --------------------------------------------------------

    fgm_metrics = run_model(
        name="FGM + EVIDENCE + SOURCE FUSION",
        checkpoint_path=FGM_CHECKPOINT,
        scaler_path=FGM_SCALER,
        test_df=test_df,
        tokenizer=tokenizer,
        evidence=evidence,
        confidence_raw=confidence_raw,
        source_feature_columns=source_feature_columns,
        device=device,
    )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST COMPARISON")
    print("=" * 70)

    print(
        f"Evidence + Source: "
        f"{baseline_metrics['macro_f1']:.4f} macro-F1"
    )

    print(
        f"FGM + Evidence + Source: "
        f"{fgm_metrics['macro_f1']:.4f} macro-F1"
    )

    print("\nTest evaluation complete.")
    print("No test-based checkpoint selection was performed.")
