
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "data" / "processed" / "splits" / "test.csv"
CHECKPOINT = ROOT / "checkpoints" / "frat_text_only_v5_best.pt"
CONFIG_PATH = ROOT / "checkpoints" / "frat_text_only_v5_config.json"
OUTPUT_DIR = ROOT / "results" / "cross_dataset_eval"


class Articles(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(
            self.texts[i],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


def main():
    for path in (TEST_CSV, CHECKPOINT, CONFIG_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    frame = pd.read_csv(TEST_CSV)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Expected text and label columns in test CSV.")

    frame = frame.dropna(subset=["label"]).copy()
    frame["label"] = frame["label"].astype(int)
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError("Expected labels 0=FAKE and 1=REAL.")

    # Do not alter the CSV. Exclude blank text only for this evaluation.
    frame["_text"] = frame["text"].fillna("").astype(str).str.strip()
    blank_count = int(frame["_text"].eq("").sum())
    frame = frame.loc[frame["_text"].ne("")].reset_index(drop=True)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model_name = config.get("model_name", "bert-base-uncased")
    max_length = int(config.get("max_length", 256))
    batch_size = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Test CSV: {TEST_CSV}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Evaluated records: {len(frame)}")
    print(f"Blank-text rows excluded: {blank_count}")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )
    try:
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(CHECKPOINT, map_location="cpu")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    loader = DataLoader(
        Articles(frame["_text"].tolist(), tokenizer, max_length),
        batch_size=batch_size,
        shuffle=False,
    )

    preds, probs = [], []
    with torch.inference_mode():
        for i, batch in enumerate(loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            with torch.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = model(input_ids=ids, attention_mask=mask).logits
            p = torch.softmax(logits.float(), dim=1)
            preds.extend(p.argmax(dim=1).cpu().tolist())
            probs.extend(p.cpu().tolist())
            if i % 100 == 0 or i == len(loader):
                print(f"Evaluated {i}/{len(loader)} batches")

    y_true = frame["label"].to_numpy()
    y_pred = np.asarray(preds)
    probs = np.asarray(probs)

    metrics = {
        "dataset": "FakeNewsNet original test split",
        "checkpoint": str(CHECKPOINT),
        "records_in_test_csv": int(len(pd.read_csv(TEST_CSV))),
        "evaluated_records": int(len(frame)),
        "blank_text_excluded": blank_count,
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
            y_true, y_pred, labels=[0, 1],
            target_names=["FAKE", "REAL"],
            output_dict=True, zero_division=0,
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "frat_v5_fakenewsnet_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    output = frame.drop(columns=["_text"]).copy()
    output["predicted_label"] = y_pred
    output["prob_fake"] = probs[:, 0]
    output["prob_real"] = probs[:, 1]
    output.to_csv(OUTPUT_DIR / "frat_v5_fakenewsnet_predictions.csv", index=False)

    print("\n=== FRAT V5: FAKENEWSNET TEST RESULTS ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall: {metrics['macro_recall']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print("Confusion matrix (true rows, predicted columns; FAKE, REAL):")
    print(np.asarray(metrics["confusion_matrix_true_rows_predicted_cols"]))
    print(classification_report(
        y_true, y_pred, labels=[0, 1],
        target_names=["FAKE", "REAL"], zero_division=0,
    ))
    print(f"Saved results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
