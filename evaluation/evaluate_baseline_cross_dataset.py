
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

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "external" / "cross_dataset_eval"
CHECKPOINT = ROOT / "checkpoints" / "text_only_baseline_best.pt"
CONFIG_PATH = ROOT / "checkpoints" / "text_only_baseline_config.json"
OUTPUT_DIR = ROOT / "results" / "baseline_cross_dataset_eval"

DATASETS = {
    "welfake": {
        "file": "welfake_standardized.csv",
        "text_col": "text",
        "label_map": {0: 1, 1: 0},
    },
    "buzzfeed_webis": {
        "file": "buzzfeed_webis_test_clean.csv",
        "text_col": "article_text",
        "label_map": {0: 0, 1: 1},
    },
}


class Articles(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        enc = self.tokenizer(
            self.texts[index],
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
    for path in (CHECKPOINT, CONFIG_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model_name = config.get("model_name", "bert-base-uncased")
    max_length = int(config.get("max_length", 256))
    batch_size = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Checkpoint:", CHECKPOINT)
    print(f"Model: {model_name} | max_length: {max_length} | device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    try:
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(CHECKPOINT, map_location="cpu")

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, spec in DATASETS.items():
        path = DATA_DIR / spec["file"]
        if not path.exists():
            raise FileNotFoundError(path)

        original = pd.read_csv(path)
        text_col = spec["text_col"]
        if not {"label", text_col}.issubset(original.columns):
            raise ValueError(f"Required columns missing in {path.name}")

        frame = original.copy()
        frame["_text"] = frame[text_col].fillna("").astype(str).str.strip()
        frame["_source_label"] = pd.to_numeric(frame["label"], errors="coerce")

        if frame["_source_label"].isna().any():
            raise ValueError(f"Invalid labels in {path.name}")

        observed = set(frame["_source_label"].astype(int).unique())
        if not observed.issubset(spec["label_map"]):
            raise ValueError(f"Unexpected labels in {path.name}: {observed}")

        frame["_true_label"] = frame["_source_label"].astype(int).map(
            spec["label_map"]
        )
        blank_count = int(frame["_text"].eq("").sum())
        frame = frame.loc[frame["_text"].ne("")].reset_index(drop=True)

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
                    device_type=device.type,
                    enabled=(device.type == "cuda"),
                ):
                    logits = model(input_ids=ids, attention_mask=mask).logits

                p = torch.softmax(logits.float(), dim=1)
                preds.extend(p.argmax(dim=1).cpu().tolist())
                probs.extend(p.cpu().tolist())

                if i % 250 == 0 or i == len(loader):
                    print(f"{name}: batch {i}/{len(loader)}")

        y_true = frame["_true_label"].to_numpy(dtype=int)
        y_pred = np.asarray(preds, dtype=int)
        probs = np.asarray(probs, dtype=float)

        metrics = {
            "dataset": name,
            "checkpoint": str(CHECKPOINT),
            "original_records": int(len(original)),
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

        output = frame.drop(
            columns=["_text", "_source_label", "_true_label"]
        ).copy()
        output["true_label_model_convention"] = y_true
        output["predicted_label"] = y_pred
        output["prob_fake"] = probs[:, 0]
        output["prob_real"] = probs[:, 1]

        metrics_path = OUTPUT_DIR / f"{name}_metrics.json"
        predictions_path = OUTPUT_DIR / f"{name}_predictions.csv"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        output.to_csv(predictions_path, index=False)

        print(f"\n=== BASELINE: {name.upper()} ===")
        print(f"Original records: {len(original)}")
        print(f"Evaluated records: {len(frame)}")
        print(f"Blank text excluded: {blank_count}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")
        print("Confusion matrix (true rows, predicted columns; FAKE, REAL):")
        print(np.asarray(metrics["confusion_matrix_true_rows_predicted_cols"]))
        print(classification_report(
            y_true, y_pred, labels=[0, 1],
            target_names=["FAKE", "REAL"], zero_division=0,
        ))
        print("Saved:", metrics_path)
        print("Saved:", predictions_path)


if __name__ == "__main__":
    main()
