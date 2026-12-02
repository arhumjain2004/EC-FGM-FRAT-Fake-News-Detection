"""
Stabilized text-only BERT + FGM-FRAT variant (v5) for EC-FGM-FRAT.

Run from the project root:
    python -m training.train_frat_baseline_v5

Implementation notes:
- The paper's Eq. (2) uses adversarial cross-entropy plus lambda times the
  SQUARED L2 norm of the clean/adversarial feature difference, inside the
  inner maximization and outer minimization.
- This script uses a one-step FGM perturbation from the clean CE gradient.
  For a squared feature-distance penalty, its gradient is zero at delta=0,
  so the first-order attack direction at the clean point is the CE gradient.
- The outer update follows the paper's displayed objective:
  adversarial CE + lambda_fr * clean/adversarial feature L2 distance.
- The paper describes f_l as a model feature output but does not clearly
  specify a BERT layer in the equation; this script uses final-layer [CLS].
- This follows the displayed objective, but is not a bit-for-bit reproduction
  of the authors' code; final-layer [CLS] is an explicit implementation choice.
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
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/splits/train.csv"
VAL = ROOT / "data/processed/splits/validation.csv"
CKPT = ROOT / "checkpoints/frat_text_only_v5_best.pt"
HISTORY = ROOT / "results/frat_text_only_v5_history.csv"
CONFIG = ROOT / "checkpoints/frat_text_only_v5_config.json"
EMBED_NAME = "bert.embeddings.word_embeddings.weight"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def text_column(df):
    for col in ("text", "article_text", "content"):
        if col in df.columns:
            return col
    raise ValueError(f"No text/article_text/content column in {list(df.columns)}")


class NewsDataset(Dataset):
    def __init__(self, path, tokenizer, max_len):
        df = pd.read_csv(path)
        if "label" not in df.columns:
            raise ValueError(f"Missing label column in {path}")
        col = text_column(df)
        df = df.dropna(subset=["label"]).reset_index(drop=True)
        self.texts = df[col].fillna("").astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        if not set(self.labels).issubset({0, 1}):
            raise ValueError("Labels must be 0=FAKE, 1=REAL")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class FGM:
    def __init__(self, model, epsilon):
        self.model = model
        self.epsilon = epsilon
        self.backup = {}

    def attack(self, grad):
        self.backup.clear()
        for name, param in self.model.named_parameters():
            if name == EMBED_NAME:
                norm = torch.norm(grad)
                if torch.isfinite(norm) and norm.item() > 0:
                    self.backup[name] = param.data.clone()
                    param.data.add_(self.epsilon * grad / (norm + 1e-12))
                return
        raise RuntimeError(f"Embedding parameter not found: {EMBED_NAME}")

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()


def evaluate(model, loader, device, amp):
    model.eval()
    losses, y_true, y_pred = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(
                    input_ids=ids,
                    attention_mask=mask,
                    labels=labels,
                    output_hidden_states=True,
                )
            losses.append(out.loss.item())
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(out.logits.argmax(dim=1).cpu().tolist())
    return (
        float(np.mean(losses)),
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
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
    parser.add_argument("--lambda-fr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")
    if args.lambda_fr < 0:
        raise ValueError("--lambda-fr must be >= 0")

    seed_all(args.seed)
    if not TRAIN.exists() or not VAL.exists():
        raise FileNotFoundError(
            "Expected train/validation CSVs in data/processed/splits"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    print(
        f"Device={device}; AMP={amp}; epsilon={args.epsilon}; "
        f"lambda_fr={args.lambda_fr}; labels 0=FAKE, 1=REAL"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_loader = DataLoader(
        NewsDataset(TRAIN, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        NewsDataset(VAL, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    ).to(device)
    model.config.output_hidden_states = True
    params = dict(model.named_parameters())
    if EMBED_NAME not in params:
        raise RuntimeError(f"Expected embedding parameter {EMBED_NAME} not found")
    embedding_weight = params[EMBED_NAME]
    fgm = FGM(model, args.epsilon)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = (
        (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    ) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    config = vars(args).copy()
    config.update(
        method="text-only BERT + stabilized FGM-FRAT adaptation; clean+adversarial CE and squared L2",
        feature_layer="final encoder layer [CLS] hidden state",
        attack_direction="current microbatch clean classification-loss embedding gradient (one-step FGM)",
        outer_objective="clean CE + adversarial CE + lambda_fr * mean per-example squared L2 feature difference (project adaptation)",
        label_mapping={"0": "FAKE", "1": "REAL"},
        effective_batch_size=args.batch_size * args.grad_accum,
    )
    CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        clean_loss_total = 0.0
        adv_loss_total = 0.0
        feature_loss_total = 0.0
        start_time = time.time()

        for step, batch in enumerate(train_loader, 1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Clean pass: obtain the clean feature and current-microbatch attack gradient.
            with torch.autocast(device_type=device.type, enabled=amp):
                clean_out = model(
                    input_ids=ids,
                    attention_mask=mask,
                    labels=labels,
                    output_hidden_states=True,
                )
                clean_loss = clean_out.loss
                clean_feature = clean_out.hidden_states[-1][:, 0, :].detach()

            # Use the current microbatch's clean CE gradient, not accumulated .grad.
            attack_grad = torch.autograd.grad(
                clean_loss,
                embedding_weight,
                retain_graph=True,
                create_graph=False,
            )[0].detach()

            # Backpropagate clean CE before perturbing embeddings in-place.
            # This is the documented stabilizing project adaptation.
            scaler.scale(clean_loss / args.grad_accum).backward()

            try:
                fgm.attack(attack_grad)
                with torch.autocast(device_type=device.type, enabled=amp):
                    adv_out = model(
                        input_ids=ids,
                        attention_mask=mask,
                        labels=labels,
                        output_hidden_states=True,
                    )
                    adv_feature = adv_out.hidden_states[-1][:, 0, :]
                    # Paper specifies an L2 feature distance; average per-example norm.
                    feature_distance = (
                        (adv_feature.float() - clean_feature.float())
                        .pow(2)
                        .sum(dim=1)
                        .mean()
                    )
                    objective = adv_out.loss + args.lambda_fr * feature_distance

                scaler.scale(objective / args.grad_accum).backward()
            finally:
                fgm.restore()

            clean_loss_total += clean_loss.detach().item()
            adv_loss_total += adv_out.loss.detach().item()
            feature_loss_total += feature_distance.detach().item()

            if step % args.log_every == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"mean_clean_ce={clean_loss_total/step:.4f} "
                    f"mean_adv_ce={adv_loss_total/step:.4f} "
                    f"mean_feature_l2={feature_loss_total/step:.4f}"
                )

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_loss, val_acc, val_f1 = evaluate(
            model, val_loader, device, amp
        )
        elapsed = time.time() - start_time
        row = {
            "epoch": epoch,
            "mean_clean_ce": clean_loss_total / len(train_loader),
            "mean_adv_ce": adv_loss_total / len(train_loader),
            "mean_feature_l2": feature_loss_total / len(train_loader),
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "seconds": elapsed,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(HISTORY, index=False)
        print(
            f"Epoch {epoch}: clean_ce={row['mean_clean_ce']:.4f}; "
            f"adv_ce={row['mean_adv_ce']:.4f}; "
            f"feature_l2={row['mean_feature_l2']:.4f}; "
            f"val_loss={val_loss:.4f}; val_acc={val_acc:.4f}; "
            f"val_macro_f1={val_f1:.4f}; seconds={elapsed:.1f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_validation_macro_f1": best_f1,
                    "config": config,
                },
                CKPT,
            )
            print(
                f"Saved best FRAT checkpoint "
                f"(validation macro-F1={best_f1:.4f})"
            )

    print(f"Training complete. Best checkpoint: {CKPT}; history: {HISTORY}")
    print("Test split was not loaded or used for model selection.")


if __name__ == "__main__":
    main()
