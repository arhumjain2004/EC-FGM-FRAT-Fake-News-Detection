"""
Evaluate the trained text-only BERT baseline on the validation split.

Run from the project root:
    python -m training.evaluate_text_only_validation

If your validation CSV is in a different location:
    python -m training.evaluate_text_only_validation --validation-csv path\to\validation.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "text_only_baseline_best.pt"
CONFIG_PATH = PROJECT_ROOT / "checkpoints" / "text_only_baseline_config.json"
OUTPUT_DIR = PROJECT_ROOT / "results"

VALIDATION_CSV_CANDIDATES = [
    PROJECT_ROOT / "data" / "splits" / "validation.csv",
    PROJECT_ROOT / "data" / "splits" / "validation_split.csv",
    PROJECT_ROOT / "data" / "processed" / "splits" / "validation.csv",
    PROJECT_ROOT / "data" / "processed" / "validation.csv",
    PROJECT_ROOT / "data" / "processed" / "validation_split.csv",
    PROJECT_ROOT / "data" / "processed" / "validation_dataset.csv",
]


def resolve_validation_csv(argument):
    if argument:
        path = Path(argument)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Validation CSV not found: {path}")
        return path

    for path in VALIDATION_CSV_CANDIDATES:
        if path.exists():
            return path

    candidates = "\n".join(f"  - {p}" for p in VALIDATION_CSV_CANDIDATES)
    raise FileNotFoundError(
        "Could not automatically locate the validation CSV. "
        "Pass --validation-csv with its path.\nChecked:\n" + candidates
    )


def find_text_column(df):
    for col in ("text", "article_text", "content"):
        if col in df.columns:
            return col
    raise ValueError(
        "No article text column found. Expected one of: "
        "'text', 'article_text', 'content'. "
        f"Available columns: {list(df.columns)}"
    )


class ArticleDataset(Dataset):
    def __init__(self, frame, tokenizer, text_col, max_length):
        self.texts = frame[text_col].fillna("").astype(str).tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validation-csv", default=None, help="Path to validation CSV"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    validation_csv = resolve_validation_csv(args.validation_csv)
    frame = pd.read_csv(validation_csv)

    required = {"label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Validation CSV is missing required columns: {sorted(missing)}"
        )

    text_col = find_text_column(frame)
    frame = frame.dropna(subset=["label"]).reset_index(drop=True)
    frame["label"] = frame["label"].astype(int)

    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(
            "Expected numeric labels 0=FAKE and 1=REAL; "
            f"found {sorted(frame['label'].unique().tolist())}"
        )

    config = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

    model_name = config.get("model_name", "bert-base-uncased")
    max_length = int(config.get("max_length", 256))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Validation CSV: {validation_csv}")
    print(f"Records: {len(frame)} | text column: {text_col}")
    print(f"Model: {model_name} | max_length: {max_length} | device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    dataset = ArticleDataset(frame, tokenizer, text_col, max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            probs = torch.softmax(outputs.logits.float(), dim=1)
            preds = torch.argmax(probs, dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

            if batch_idx % 200 == 0 or batch_idx == len(loader):
                print(f"Evaluated {batch_idx}/{len(loader)} batches")

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_preds)
    y_prob = np.asarray(all_probs)

    metrics = {
        "model": "text_only_bert",
        "checkpoint": str(CHECKPOINT_PATH),
        "validation_csv": str(validation_csv),
        "validation_records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix_true_rows_predicted_cols": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "class_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            output_dict=True,
            zero_division=0,
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / "text_only_baseline_validation_metrics.json"
    predictions_path = OUTPUT_DIR / "text_only_baseline_validation_predictions.csv"

    output = frame.copy()
    output["true_label"] = y_true
    output["predicted_label"] = y_pred
    output["prob_fake"] = y_prob[:, 0]
    output["prob_real"] = y_prob[:, 1]
    output.to_csv(predictions_path, index=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nTEXT-ONLY BERT VALIDATION RESULTS")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro-F1:        {metrics['macro_f1']:.4f}")
    print(
        "\nConfusion matrix (rows=true [FAKE, REAL], "
        "columns=predicted [FAKE, REAL]):"
    )
    print(np.asarray(metrics["confusion_matrix_true_rows_predicted_cols"]))
    print("\nClass report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            zero_division=0,
        )
    )
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")
    print("The validation split was used for evaluation only, not training.")


if __name__ == "__main__":
    main()
