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
from models.evidence_fusion_model import BertEvidenceSourceFusionClassifier

ROOT = Path.cwd()
SPLIT_DIR = ROOT / "data/processed/splits"
FEATURE_FILE = ROOT / "data/processed/source_features_numeric.csv"
SOURCE_MANIFEST = ROOT / "data/processed/source_feature_columns.txt"
EVIDENCE_DIR = ROOT / "data/processed/evidence_article_features"
CHECKPOINT_PATH = ROOT / "checkpoints/evidence_fgm/best_model.pt"
SCALER_PATH = ROOT / "checkpoints/evidence_fgm/confidence_scaler.json"

PREDICTIONS_PATH = ROOT / "results/fgm_fusion_validation_predictions.csv"
METRICS_PATH = ROOT / "results/fgm_fusion_validation_metrics.json"

BATCH_SIZE = 2
LABEL_NAMES = ["FAKE", "REAL"]


class ValidationDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        encoded = self.tokenizer(
            str(row["text"]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "evidence_embedding": torch.tensor(
                row["_evidence"], dtype=torch.float32
            ),
            "source_features": torch.tensor(
                row["_source"], dtype=torch.float32
            ),
            "confidence_features": torch.tensor(
                row["_confidence"], dtype=torch.float32
            ),
            "labels": torch.tensor(int(row["label"]), dtype=torch.long),
            "id": str(row["id"]),
        }


def main():
    for path in [
        CHECKPOINT_PATH, SCALER_PATH, SOURCE_MANIFEST, FEATURE_FILE,
        SPLIT_DIR / "validation.csv",
        EVIDENCE_DIR / "validation_evidence_vectors.npy",
        EVIDENCE_DIR / "validation_confidence_raw.npy",
        EVIDENCE_DIR / "validation_manifest.csv",
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=False
    )
    scaler = json.loads(SCALER_PATH.read_text(encoding="utf-8"))

    source_cols = [
        x.strip()
        for x in SOURCE_MANIFEST.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    expected_source_cols = checkpoint["source_feature_columns"]
    expected_conf_cols = checkpoint["confidence_features"]

    if source_cols != expected_source_cols:
        raise ValueError("Source-feature column order differs from checkpoint.")
    if scaler["features"] != expected_conf_cols:
        raise ValueError("Confidence-scaler feature order differs from checkpoint.")

    val = pd.read_csv(SPLIT_DIR / "validation.csv")
    if "text" not in val.columns:
        text_col = next(
            (c for c in ["article_text", "content"] if c in val.columns), None
        )
        if text_col is None:
            raise ValueError("Cannot find validation article text column.")
        val = val.rename(columns={text_col: "text"})

    if not {"id", "label", "text"}.issubset(val.columns):
        raise ValueError("Validation split needs id, label and article text.")
    val["id"] = val["id"].astype(str)
    if val["id"].duplicated().any():
        raise ValueError("Duplicate validation IDs.")

    # Join source features by ID, never by assumed row position.
    source = pd.read_csv(FEATURE_FILE)
    source["id"] = source["id"].astype(str)
    if source["id"].duplicated().any():
        raise ValueError("Duplicate IDs in source feature table.")
    if not set(source_cols).issubset(source.columns):
        raise ValueError("Source feature table does not match its manifest.")

    val = val.drop(columns=[c for c in source_cols if c in val.columns])
    val = val.merge(
        source[["id"] + source_cols],
        on="id", how="left", validate="one_to_one", indicator=True
    )
    if (val["_merge"] != "both").any():
        raise ValueError("Some validation IDs lack source features.")
    val = val.drop(columns="_merge")

    # Confirm evidence feature rows correspond to validation IDs and order.
    manifest = pd.read_csv(EVIDENCE_DIR / "validation_manifest.csv")
    if "article_id" in manifest.columns and "id" not in manifest.columns:
        manifest = manifest.rename(columns={"article_id": "id"})
    if "id" not in manifest.columns:
        raise ValueError(
            f"Evidence manifest needs an id/article_id column; found {manifest.columns.tolist()}"
        )
    manifest["id"] = manifest["id"].astype(str)
    if manifest["id"].duplicated().any():
        raise ValueError("Duplicate IDs in evidence manifest.")
    if "label" in manifest.columns:
        check = val[["id", "label"]].merge(
            manifest[["id", "label"]], on="id", how="left",
            suffixes=("_split", "_manifest"), validate="one_to_one"
        )
        if check["label_manifest"].isna().any():
            raise ValueError("Evidence manifest missing validation IDs.")
        if not np.array_equal(
            check["label_split"].to_numpy(),
            check["label_manifest"].to_numpy()
        ):
            raise ValueError("Validation labels disagree with evidence manifest.")

    # Feature arrays are row-aligned with the saved manifest.
    val = val.merge(
        manifest[["id"]].assign(_manifest_order=np.arange(len(manifest))),
        on="id", how="left", validate="one_to_one"
    )
    if val["_manifest_order"].isna().any():
        raise ValueError("Some validation IDs are missing from evidence manifest.")
    val = val.sort_values("_manifest_order").reset_index(drop=True)
    manifest_ids = manifest["id"].tolist()
    if val["id"].tolist() != manifest_ids:
        raise ValueError("Could not align validation rows with evidence manifest.")

    evidence = np.load(EVIDENCE_DIR / "validation_evidence_vectors.npy")
    confidence = np.load(EVIDENCE_DIR / "validation_confidence_raw.npy")
    if evidence.shape != (len(val), 384):
        raise ValueError(f"Unexpected evidence array shape: {evidence.shape}")
    if confidence.shape != (len(val), 5):
        raise ValueError(f"Unexpected confidence array shape: {confidence.shape}")
    if not np.isfinite(evidence).all() or not np.isfinite(confidence).all():
        raise ValueError("Evidence/confidence arrays contain non-finite values.")

    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    std[std == 0] = 1.0
    confidence = (confidence - mean) / std

    source_values = val[source_cols].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float32)
    labels = pd.to_numeric(val["label"], errors="coerce").to_numpy()
    if not np.isfinite(source_values).all():
        raise ValueError("Source features contain missing/non-finite values.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Validation labels must be 0/1.")

    val["_evidence"] = list(evidence.astype(np.float32))
    val["_source"] = list(source_values)
    val["_confidence"] = list(confidence.astype(np.float32))

    max_length = int(checkpoint["max_length"])
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["model_name"], use_fast=True
    )
    loader = DataLoader(
        ValidationDataset(val, tokenizer, max_length),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = BertEvidenceSourceFusionClassifier(
        model_name=checkpoint["model_name"],
        source_feature_dim=len(source_cols),
        confidence_feature_dim=len(expected_conf_cols),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    ids, y_true, y_pred, p_fake, p_real = [], [], [], [], []
    with torch.inference_mode():
        for i, batch in enumerate(loader, 1):
            output = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["evidence_embedding"].to(device),
                batch["source_features"].to(device),
                batch["confidence_features"].to(device),
            )
            probs = torch.softmax(output["logits"].float(), dim=1)
            pred = probs.argmax(dim=1)

            ids.extend(batch["id"])
            y_true.extend(batch["labels"].tolist())
            y_pred.extend(pred.cpu().tolist())
            p_fake.extend(probs[:, 0].cpu().tolist())
            p_real.extend(probs[:, 1].cpu().tolist())

            if i % 100 == 0 or i == len(loader):
                print(f"Evaluated {i}/{len(loader)} batches", flush=True)

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="macro", zero_division=0
    )
    metrics = {
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_recorded_val_macro_f1": float(checkpoint["val_macro_f1"]),
        "validation_records": len(y_true),
        "label_mapping": {"0": "FAKE", "1": "REAL"},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "confusion_matrix_labels_fake_real": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=LABEL_NAMES,
            output_dict=True, zero_division=0
        ),
        "note": "Evaluation only; no training or checkpoint selection performed.",
    }

    predictions = pd.DataFrame({
        "id": ids,
        "true_label": y_true,
        "true_class": [LABEL_NAMES[x] for x in y_true],
        "predicted_label": y_pred,
        "predicted_class": [LABEL_NAMES[x] for x in y_pred],
        "prob_fake": p_fake,
        "prob_real": p_real,
        "correct": [a == b for a, b in zip(y_true, y_pred)],
    })

    RESULT_DIR = ROOT / "results"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nFGM FUSION VALIDATION RESULTS")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Accuracy:         {metrics['accuracy']:.4f}")
    print(f"Macro precision:  {metrics['macro_precision']:.4f}")
    print(f"Macro recall:     {metrics['macro_recall']:.4f}")
    print(f"Macro F1:         {metrics['macro_f1']:.4f}")
    print("Confusion matrix [FAKE, REAL]:")
    print(metrics["confusion_matrix_labels_fake_real"])
    print(f"Predictions saved: {PREDICTIONS_PATH}")
    print(f"Metrics saved:     {METRICS_PATH}")


if __name__ == "__main__":
    main()
