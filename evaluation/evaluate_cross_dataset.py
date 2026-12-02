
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
CHECKPOINT = ROOT / "checkpoints" / "frat_text_only_v5_best.pt"
CONFIG_PATH = ROOT / "checkpoints" / "frat_text_only_v5_config.json"
OUTPUT_DIR = ROOT / "results" / "cross_dataset_eval"

DATASETS = {
    "welfake": {
        "file": "welfake_standardized.csv",
        "text_col": "text",
        # Original WELFake labels: 0=REAL, 1=FAKE
        "label_map": {0: 1, 1: 0},
    },
    "buzzfeed_webis": {
        "file": "buzzfeed_webis_test_clean.csv",
        "text_col": "article_text",
        # BuzzFeed labels already match model: 0=FAKE, 1=REAL
        "label_map": {0: 0, 1: 1},
    },
}


class ArticleDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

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
        }


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    model_name = config.get("model_name", "bert-base-uncased")
    max_length = int(config.get("max_length", 256))
    batch_size = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Model: {model_name}")
    print(f"Max length: {max_length} | Batch size: {batch_size} | Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    try:
        checkpoint = torch.load(
            CHECKPOINT, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(CHECKPOINT, map_location="cpu")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_name, spec in DATASETS.items():
        path = DATA_DIR / spec["file"]
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        original = pd.read_csv(path)
        text_col = spec["text_col"]

        required = {"label", text_col}
        missing = required - set(original.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

        # Preserve original labels/text; normalize labels only in memory.
        frame = original.copy()
        frame["_text"] = frame[text_col].fillna("").astype(str).str.strip()
        frame["_original_label"] = pd.to_numeric(frame["label"], errors="coerce")

        if frame["_original_label"].isna().any():
            raise ValueError(f"{path.name} contains missing/non-numeric labels")

        observed_labels = set(frame["_original_label"].astype(int).unique())
        if not observed_labels.issubset(set(spec["label_map"])):
            raise ValueError(
                f"Unexpected labels in {path.name}: {sorted(observed_labels)}"
            )

        frame["_true_label"] = (
            frame["_original_label"].astype(int).map(spec["label_map"])
        )

        blank_mask = frame["_text"].eq("")
        blank_count = int(blank_mask.sum())
        evaluated = frame.loc[~blank_mask].copy().reset_index(drop=True)

        if evaluated.empty:
            raise ValueError(f"No nonblank articles to evaluate in {path.name}")

        dataset = ArticleDataset(
            evaluated["_text"].tolist(), tokenizer, max_length
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        predictions = []
        probabilities = []

        with torch.inference_mode():
            for batch_idx, batch in enumerate(loader, start=1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                with torch.autocast(
                    device_type=device.type,
                    enabled=(device.type == "cuda"),
                ):
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    ).logits

                probs = torch.softmax(logits.float(), dim=1)
                predictions.extend(probs.argmax(dim=1).cpu().tolist())
                probabilities.extend(probs.cpu().tolist())

                if batch_idx % 250 == 0 or batch_idx == len(loader):
                    print(
                        f"{dataset_name}: batch {batch_idx}/{len(loader)}"
                    )

        y_true = evaluated["_true_label"].to_numpy(dtype=int)
        y_pred = np.asarray(predictions, dtype=int)
        y_prob = np.asarray(probabilities, dtype=float)

        metrics = {
            "dataset": dataset_name,
            "checkpoint": str(CHECKPOINT),
            "model_name": model_name,
            "max_length": max_length,
            "original_records": int(len(original)),
            "evaluated_records": int(len(evaluated)),
            "blank_text_excluded": blank_count,
            "label_mapping_applied_to_metrics": {
                str(k): v for k, v in spec["label_map"].items()
            },
            "label_convention_for_metrics": {"0": "FAKE", "1": "REAL"},
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(
                precision_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "macro_recall": float(
                recall_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "macro_f1": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            ),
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

        predictions_frame = evaluated.drop(
            columns=["_text", "_original_label", "_true_label"]
        ).copy()
        predictions_frame["true_label_model_convention"] = y_true
        predictions_frame["predicted_label"] = y_pred
        predictions_frame["prob_fake"] = y_prob[:, 0]
        predictions_frame["prob_real"] = y_prob[:, 1]

        metrics_path = OUTPUT_DIR / f"{dataset_name}_metrics.json"
        predictions_path = OUTPUT_DIR / f"{dataset_name}_predictions.csv"

        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        predictions_frame.to_csv(predictions_path, index=False)

        print(f"\n=== {dataset_name.upper()} RESULTS ===")
        print(f"Original records: {len(original)}")
        print(f"Evaluated records: {len(evaluated)}")
        print(f"Blank-text rows excluded: {blank_count}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro precision: {metrics['macro_precision']:.4f}")
        print(f"Macro recall: {metrics['macro_recall']:.4f}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")
        print("Confusion matrix (rows=true [FAKE, REAL], columns=predicted [FAKE, REAL]):")
        print(np.asarray(metrics["confusion_matrix_true_rows_predicted_cols"]))
        print(classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            zero_division=0,
        ))
        print(f"Saved metrics: {metrics_path}")
        print(f"Saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()
