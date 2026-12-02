"""
FGM adversarial fine-tuning baseline for text-only BERT.

Run from the project root:
    python -m training.train_fgm_baseline

This implements the FGM adversarial-training stage only. It does NOT yet
implement the paper-specific FRAT feature regularizer.

Expected split files:
    data/processed/splits/train.csv
    data/processed/splits/validation.csv

Expected columns:
    label (0=FAKE, 1=REAL) and one of text/article_text/content.

The default epsilon is 0.8 as an initial experiment setting; validate/tune
using validation data only. Do not use the held-out test split for selection.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = PROJECT_ROOT / "data" / "processed" / "splits" / "train.csv"
VAL_CSV = PROJECT_ROOT / "data" / "processed" / "splits" / "validation.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_text_column(df):
    for name in ("text", "article_text", "content"):
        if name in df.columns:
            return name
    raise ValueError(
        "Could not find article text column. Expected one of "
        "'text', 'article_text', 'content'. Columns: " + str(list(df.columns))
    )


class NewsDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length):
        self.frame = pd.read_csv(csv_path)
        if "label" not in self.frame.columns:
            raise ValueError(f"'label' column missing from {csv_path}")
        self.text_col = get_text_column(self.frame)
        self.frame = self.frame.dropna(subset=["label"]).reset_index(drop=True)
        self.texts = self.frame[self.text_col].fillna("").astype(str).tolist()
        self.labels = self.frame["label"].astype(int).tolist()
        if not set(self.labels).issubset({0, 1}):
            raise ValueError("Labels must be 0=FAKE and 1=REAL.")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class FGM:
    """FGM perturbation of BERT's input word-embedding matrix."""

    def __init__(self, model, epsilon=0.8):
        self.model = model
        self.epsilon = float(epsilon)
        self.backup = {}

    def attack(self):
        self.backup.clear()
        for name, param in self.model.named_parameters():
            if name == "bert.embeddings.word_embeddings.weight":
                if param.grad is None:
                    return
                grad = param.grad
                grad_norm = torch.norm(grad)
                if torch.isfinite(grad_norm) and grad_norm > 0:
                    self.backup[name] = param.data.clone()
                    r_at = self.epsilon * grad / (grad_norm + 1e-12)
                    param.data.add_(r_at)
                return
        raise RuntimeError(
            "Could not locate bert.embeddings.word_embeddings.weight. "
            "This script expects bert-base-uncased with BertForSequenceClassification."
        )

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()


def evaluate(model, loader, device, amp_enabled):
    model.eval()
    losses, labels_all, preds_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            losses.append(float(out.loss.detach().cpu()))
            preds = torch.argmax(out.logits, dim=1)
            labels_all.extend(labels.cpu().tolist())
            preds_all.extend(preds.cpu().tolist())
    return (
        float(np.mean(losses)),
        float(accuracy_score(labels_all, preds_all)),
        float(f1_score(labels_all, preds_all, average="macro", zero_division=0)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epsilon", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Training split not found: {TRAIN_CSV}")
    if not VAL_CSV.exists():
        raise FileNotFoundError(f"Validation split not found: {VAL_CSV}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and not args.no_amp
    print(f"Device: {device} | AMP: {amp_enabled}")
    print(f"FGM epsilon: {args.epsilon}")
    print("Labels: 0=FAKE, 1=REAL")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = NewsDataset(TRAIN_CSV, tokenizer, args.max_length)
    val_ds = NewsDataset(VAL_CSV, tokenizer, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    ).to(device)
    fgm = FGM(model, epsilon=args.epsilon)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    updates_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_steps = updates_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CHECKPOINT_DIR / "fgm_text_only_best.pt"
    config_path = CHECKPOINT_DIR / "fgm_text_only_config.json"
    history_path = RESULTS_DIR / "fgm_text_only_history.csv"

    config = vars(args).copy()
    config.update({
        "train_csv": str(TRAIN_CSV),
        "validation_csv": str(VAL_CSV),
        "label_mapping": {"0": "FAKE", "1": "REAL"},
        "method": "text-only BERT with FGM adversarial training; FRAT not yet included",
        "effective_batch_size": args.batch_size * args.grad_accum,
    })
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        epoch_start = time.time()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Clean pass: scaled loss is divided for gradient accumulation.
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                clean_out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                clean_loss = clean_out.loss
                scaled_clean_loss = clean_loss / args.grad_accum
            scaler.scale(scaled_clean_loss).backward()

            # FGM pass: perturb embeddings using the accumulated gradient,
            # backpropagate adversarial loss, then always restore embeddings.
            try:
                fgm.attack()
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    adv_out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    adv_loss = adv_out.loss
                    scaled_adv_loss = adv_loss / args.grad_accum
                scaler.scale(scaled_adv_loss).backward()
            finally:
                fgm.restore()

            running_loss += float(clean_loss.detach().cpu())
            if step % args.log_every == 0 or step == len(train_loader):
                mean_loss = running_loss / step
                print(
                    f"Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"mean_clean_loss={mean_loss:.4f}"
                )

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(1, len(train_loader))
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device, amp_enabled)
        elapsed = time.time() - epoch_start
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "seconds": elapsed,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(history_path, index=False)

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}; "
            f"val_loss={val_loss:.4f}; val_acc={val_acc:.4f}; "
            f"val_macro_f1={val_f1:.4f}; seconds={elapsed:.1f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_validation_macro_f1": best_val_f1,
                    "config": config,
                },
                best_path,
            )
            print(f"Saved new best FGM checkpoint (validation macro-F1={best_val_f1:.4f}).")

    print("FGM training complete.")
    print(f"Best checkpoint: {best_path}")
    print(f"Config: {config_path}")
    print(f"History: {history_path}")
    print("The test split was not evaluated or used for model selection.")


if __name__ == "__main__":
    main()
