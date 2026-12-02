"""Train a text-only BERT baseline using the project's existing data splits.

Run from the project root:
    python -m training.train_text_only_baseline

This baseline uses article text only (no source features), the same train/validation
splits, and validation macro-F1 checkpoint selection. The held-out test split is
not loaded or evaluated here.
"""
from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 2
GRAD_ACCUM = 4
EPOCHS = 3
LEARNING_RATE = 3e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
SEED = 42
NUM_WORKERS = 0
USE_AMP = True
LOG_EVERY = 500


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_text_column(frame):
    for name in ("text", "article_text", "content"):
        if name in frame.columns:
            return name
    raise ValueError("Could not find article text column (expected text/article_text/content).")


class ArticleDataset(Dataset):
    def __init__(self, csv_path, tokenizer):
        self.frame = pd.read_csv(csv_path)
        if not {"id", "label"}.issubset(self.frame.columns):
            raise ValueError(f"{csv_path} must contain id and label columns.")
        self.text_col = find_text_column(self.frame)
        self.frame["id"] = self.frame["id"].astype(str)
        if self.frame["id"].duplicated().any():
            raise ValueError(f"Duplicate IDs found in {csv_path}.")
        self.texts = self.frame[self.text_col].fillna("").astype(str).tolist()
        if any(not t.strip() for t in self.texts):
            raise ValueError(f"Empty article text found in {csv_path}.")
        labels = pd.to_numeric(self.frame["label"], errors="coerce")
        if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
            raise ValueError(f"Labels in {csv_path} must be binary 0/1.")
        self.labels = labels.astype("int64").tolist()
        self.ids = self.frame["id"].tolist()
        self.tokenizer = tokenizer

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
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
            "id": self.ids[index],
        }


def evaluate(model, loader, device, amp_enabled):
    model.eval()
    losses, labels_all, preds_all = [], [], []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            losses.append(float(output.loss.float().item()))
            preds_all.extend(output.logits.argmax(dim=1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(labels_all, preds_all)),
        "macro_f1": float(f1_score(labels_all, preds_all, average="macro", zero_division=0)),
    }


def main():
    set_seed(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = SPLIT_DIR / "train.csv"
    val_path = SPLIT_DIR / "validation.csv"
    for path in (train_path, val_path):
        if not path.exists():
            raise FileNotFoundError(f"Required split not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(USE_AMP and device.type == "cuda")
    print(f"Device: {device}; AMP: {amp_enabled}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    train_ds = ArticleDataset(train_path, tokenizer)
    val_ds = ArticleDataset(val_path, tokenizer)
    train_ids, val_ids = set(train_ds.ids), set(val_ds.ids)
    overlap = train_ids.intersection(val_ids)
    if overlap:
        raise ValueError(f"Train/validation ID overlap detected: {len(overlap)}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    updates_per_epoch = (len(train_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM
    total_steps = updates_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    print(f"Train rows: {len(train_ds)}; batches: {len(train_loader)}")
    print(f"Validation rows: {len(val_ds)}; batches: {len(val_loader)}")
    print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM}; epochs: {EPOCHS}")
    print("Text-only baseline: source features are not used.")
    print("Test split will not be loaded or evaluated during training.")

    best_f1 = -1.0
    history = []
    best_path = CHECKPOINT_DIR / "text_only_baseline_best.pt"
    config_path = CHECKPOINT_DIR / "text_only_baseline_config.json"
    history_path = RESULT_DIR / "text_only_baseline_history.csv"

    config = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "seed": SEED,
        "selection_metric": "validation_macro_f1",
        "input_features": ["article_text"],
        "test_split_used_during_training": False,
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_losses = []
        epoch_start = time.time()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = output.loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            batch_losses.append(float(loss.detach().float().item() * GRAD_ACCUM))

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % LOG_EVERY == 0 or step == len(train_loader):
                recent = batch_losses[-LOG_EVERY:]
                print(
                    f"Epoch {epoch}/{EPOCHS} step {step}/{len(train_loader)} "
                    f"mean_loss={np.mean(recent):.4f}",
                    flush=True,
                )

        train_loss = float(np.mean(batch_losses))
        val_metrics = evaluate(model, val_loader, device, amp_enabled)
        elapsed = time.time() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": elapsed,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}; "
            f"val_loss={val_metrics['loss']:.4f}; "
            f"val_acc={val_metrics['accuracy']:.4f}; "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}; "
            f"seconds={elapsed:.1f}",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_validation_macro_f1": best_f1,
                    "config": config,
                },
                best_path,
            )
            print(f"Saved new best checkpoint (validation macro-F1={best_f1:.4f}).")

    print(f"Training complete. Best checkpoint: {best_path}")
    print(f"History: {history_path}")
    print("Note: test split was not evaluated or used for model selection.")


if __name__ == "__main__":
    main()
