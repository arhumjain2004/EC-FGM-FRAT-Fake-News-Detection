from pathlib import Path
import sys
import json
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from models.evidence_fusion_model import BertEvidenceSourceFusionClassifier


MODEL_NAME = "bert-base-uncased"

TRAIN_PATH = Path("data/processed/splits/train.csv")
VAL_PATH = Path("data/processed/splits/validation.csv")
SOURCE_FEATURE_PATH = Path("data/processed/source_features_numeric.csv")

EVIDENCE_DIR = Path("data/processed/evidence_article_features")

TRAIN_EVIDENCE_PATH = EVIDENCE_DIR / "train_evidence_vectors.npy"
VAL_EVIDENCE_PATH = EVIDENCE_DIR / "validation_evidence_vectors.npy"

TRAIN_CONF_PATH = EVIDENCE_DIR / "train_confidence_raw.npy"
VAL_CONF_PATH = EVIDENCE_DIR / "validation_confidence_raw.npy"

CHECKPOINT_DIR = Path("checkpoints/evidence_fgm")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

SCALER_PATH = CHECKPOINT_DIR / "confidence_scaler.json"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"

MAX_LENGTH = 256
BATCH_SIZE = 2

# FGM uses the current minibatch gradient directly.
# Therefore no gradient accumulation is used in this run.
GRAD_ACCUM = 1

EPOCHS = 3
LEARNING_RATE = 3e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

SOURCE_FEATURE_DIM = 12
CONFIDENCE_FEATURE_DIM = 5

# Standard FGM perturbation strength.
FGM_EPSILON = 1.0

NUM_WORKERS = 0
SEED = 42
USE_AMP = False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EvidenceFusionDataset(Dataset):

    source_feature_columns = None

    def __init__(
        self,
        dataframe,
        tokenizer,
        evidence_vectors,
        confidence_features,
        max_length,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.evidence_vectors = evidence_vectors
        self.confidence_features = confidence_features
        self.max_length = max_length

        if len(self.df) != len(self.evidence_vectors):
            raise ValueError(
                f"Dataset rows ({len(self.df)}) != "
                f"evidence vectors ({len(self.evidence_vectors)})"
            )

        if len(self.df) != len(self.confidence_features):
            raise ValueError(
                f"Dataset rows ({len(self.df)}) != "
                f"confidence rows ({len(self.confidence_features)})"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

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


class FGM:

    def __init__(self, model, epsilon=1.0):
        self.model = model
        self.epsilon = epsilon
        self.backup = {}

    def attack(self):

        # Perturb only BERT parameters.
        for name, param in self.model.named_parameters():

            if (
                param.requires_grad
                and param.grad is not None
                and name.startswith("bert.")
            ):

                grad = param.grad

                norm = torch.norm(grad)

                if norm != 0 and not torch.isnan(norm):

                    self.backup[name] = param.data.clone()

                    r_at = (
                        self.epsilon
                        * grad
                        / (norm + 1e-12)
                    )

                    param.data.add_(r_at)

    def restore(self):

        for name, original in self.backup.items():
            self.model.state_dict()[name].copy_(original)

        self.backup.clear()


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    labels_all = []
    predictions_all = []

    total_loss = 0.0
    total_examples = 0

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
            labels=labels,
        )

        loss = outputs["loss"]

        predictions = outputs["logits"].argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

        labels_all.extend(
            labels.cpu().numpy().tolist()
        )

        predictions_all.extend(
            predictions.cpu().numpy().tolist()
        )

    accuracy = accuracy_score(
        labels_all,
        predictions_all,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels_all,
            predictions_all,
            average="macro",
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        labels_all,
        predictions_all,
        labels=[0, 1],
    )

    return {
        "loss": total_loss / total_examples,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": cm,
    }


if __name__ == "__main__":

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("FGM + EVIDENCE + SOURCE FUSION")
    print("=" * 70)

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    # --------------------------------------------------------
    # Load article splits
    # --------------------------------------------------------

    print("\nLoading article splits...")

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    required_columns = [
        "id",
        "text",
        "label",
    ]

    for column in required_columns:

        if column not in train_df.columns:
            raise ValueError(
                f"Train split missing: {column}"
            )

        if column not in val_df.columns:
            raise ValueError(
                f"Validation split missing: {column}"
            )

    print("Train articles:", len(train_df))
    print("Validation articles:", len(val_df))

    # --------------------------------------------------------
    # Source features
    # --------------------------------------------------------

    print("\nLoading source features...")

    source_df = pd.read_csv(
        SOURCE_FEATURE_PATH
    )

    if "id" not in source_df.columns:
        raise ValueError(
            "source_features_numeric.csv must contain id"
        )

    source_feature_columns = [
        c for c in source_df.columns
        if c != "id"
    ]

    if len(source_feature_columns) != SOURCE_FEATURE_DIM:
        raise ValueError(
            f"Expected {SOURCE_FEATURE_DIM} source features, "
            f"found {len(source_feature_columns)}"
        )

    missing_train = [
        c for c in source_feature_columns
        if c not in train_df.columns
    ]

    missing_val = [
        c for c in source_feature_columns
        if c not in val_df.columns
    ]

    if missing_train:
        raise ValueError(
            f"Train split missing source features: {missing_train}"
        )

    if missing_val:
        raise ValueError(
            f"Validation split missing source features: {missing_val}"
        )

    if train_df[source_feature_columns].isna().any().any():
        raise ValueError(
            "Missing source features in train"
        )

    if val_df[source_feature_columns].isna().any().any():
        raise ValueError(
            "Missing source features in validation"
        )

    EvidenceFusionDataset.source_feature_columns = (
        source_feature_columns
    )

    print(
        "Source features found directly "
        "in train/validation splits."
    )

    # --------------------------------------------------------
    # Split overlap
    # --------------------------------------------------------

    train_ids = set(
        train_df["id"].astype(str)
    )

    val_ids = set(
        val_df["id"].astype(str)
    )

    overlap = train_ids.intersection(val_ids)

    if overlap:
        raise ValueError(
            f"Train/validation overlap: {len(overlap)}"
        )

    print("Train/validation overlap: 0")

    # --------------------------------------------------------
    # Evidence
    # --------------------------------------------------------

    print("\nLoading evidence representations...")

    train_evidence = np.load(
        TRAIN_EVIDENCE_PATH
    )

    val_evidence = np.load(
        VAL_EVIDENCE_PATH
    )

    train_confidence = np.load(
        TRAIN_CONF_PATH
    )

    val_confidence = np.load(
        VAL_CONF_PATH
    )

    print(
        "Train evidence:",
        train_evidence.shape,
    )

    print(
        "Validation evidence:",
        val_evidence.shape,
    )

    print(
        "Train confidence:",
        train_confidence.shape,
    )

    print(
        "Validation confidence:",
        val_confidence.shape,
    )

    if train_evidence.shape != (
        len(train_df),
        384,
    ):
        raise ValueError(
            f"Unexpected train evidence shape: "
            f"{train_evidence.shape}"
        )

    if val_evidence.shape != (
        len(val_df),
        384,
    ):
        raise ValueError(
            f"Unexpected validation evidence shape: "
            f"{val_evidence.shape}"
        )

    if train_confidence.shape != (
        len(train_df),
        5,
    ):
        raise ValueError(
            f"Unexpected train confidence shape: "
            f"{train_confidence.shape}"
        )

    if val_confidence.shape != (
        len(val_df),
        5,
    ):
        raise ValueError(
            f"Unexpected validation confidence shape: "
            f"{val_confidence.shape}"
        )

    # --------------------------------------------------------
    # Normalize confidence using TRAIN only
    # --------------------------------------------------------

    print(
        "\nNormalizing retrieval confidence..."
    )

    confidence_mean = train_confidence.mean(
        axis=0
    )

    confidence_std = train_confidence.std(
        axis=0
    )

    confidence_std[
        confidence_std < 1e-8
    ] = 1.0

    train_confidence = (
        train_confidence - confidence_mean
    ) / confidence_std

    val_confidence = (
        val_confidence - confidence_mean
    ) / confidence_std

    scaler_info = {
        "features": [
            "best_reranker",
            "best_faiss",
            "mean_reranker",
            "passages_above_m4",
            "score_gap",
        ],
        "mean": confidence_mean.tolist(),
        "std": confidence_std.tolist(),
    }

    with open(
        SCALER_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            scaler_info,
            f,
            indent=2,
        )

    print(
        "Confidence scaler saved:",
        SCALER_PATH,
    )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # --------------------------------------------------------
    # Dataset / DataLoader
    # --------------------------------------------------------

    train_dataset = EvidenceFusionDataset(
        dataframe=train_df,
        tokenizer=tokenizer,
        evidence_vectors=train_evidence,
        confidence_features=train_confidence,
        max_length=MAX_LENGTH,
    )

    val_dataset = EvidenceFusionDataset(
        dataframe=val_df,
        tokenizer=tokenizer,
        evidence_vectors=val_evidence,
        confidence_features=val_confidence,
        max_length=MAX_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nLoading evidence-fusion model..."
    )

    model = BertEvidenceSourceFusionClassifier(
        model_name=MODEL_NAME,
        source_feature_dim=SOURCE_FEATURE_DIM,
        confidence_feature_dim=CONFIDENCE_FEATURE_DIM,
    )

    model.to(device)

    print(
        "Fusion dimension:",
        model.fusion_dim,
    )

    print(
        "FGM epsilon:",
        FGM_EPSILON,
    )

    # --------------------------------------------------------
    # Optimizer / scheduler
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    total_training_steps = (
        len(train_loader) * EPOCHS
    )

    warmup_steps = int(
        total_training_steps
        * WARMUP_RATIO
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )
    )

    # FGM is run in full FP32 for numerical stability.
    # No AMP gradient scaler is used in this experiment.

    fgm = FGM(
        model,
        epsilon=FGM_EPSILON,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_val_f1 = -1.0

    print("\nStarting FGM training...")
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Gradient accumulation:", GRAD_ACCUM)
    print("Learning rate:", LEARNING_RATE)
    print("Warmup steps:", warmup_steps)

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()

        running_loss = 0.0

        optimizer.zero_grad(
            set_to_none=True
        )

        for step, batch in enumerate(
            train_loader
        ):

            input_ids = batch[
                "input_ids"
            ].to(
                device,
                non_blocking=True,
            )

            attention_mask = batch[
                "attention_mask"
            ].to(
                device,
                non_blocking=True,
            )

            evidence_embedding = batch[
                "evidence_embedding"
            ].to(
                device,
                non_blocking=True,
            )

            source_features = batch[
                "source_features"
            ].to(
                device,
                non_blocking=True,
            )

            confidence_features = batch[
                "confidence_features"
            ].to(
                device,
                non_blocking=True,
            )

            labels = batch[
                "labels"
            ].to(
                device,
                non_blocking=True,
            )

            # ------------------------------------------------
            # Clean forward/backward (FP32)
            # ------------------------------------------------

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                evidence_embedding=evidence_embedding,
                source_features=source_features,
                confidence_features=confidence_features,
                labels=labels,
            )

            clean_loss = outputs["loss"]

            # Clean gradient.
            clean_loss.backward()

            # ------------------------------------------------
            # FGM attack
            # ------------------------------------------------

            fgm.attack()

            # ------------------------------------------------
            # Adversarial forward/backward (FP32)
            # ------------------------------------------------

            adv_outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                evidence_embedding=evidence_embedding,
                source_features=source_features,
                confidence_features=confidence_features,
                labels=labels,
            )

            adv_loss = adv_outputs["loss"]

            adv_loss.backward()

            # Restore original BERT parameters.
            fgm.restore()

            # ------------------------------------------------
            # Optimizer step
            # ------------------------------------------------

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(
                set_to_none=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            running_loss += (
                clean_loss.item()
                + adv_loss.item()
            ) / 2.0

        train_loss = (
            running_loss
            / len(train_loader)
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        metrics = evaluate(
            model,
            val_loader,
            device,
        )

        print("\n" + "-" * 70)
        print(
            f"Epoch {epoch}/{EPOCHS}"
        )
        print(
            f"Train loss:       {train_loss:.4f}"
        )
        print(
            f"Val loss:         {metrics['loss']:.4f}"
        )
        print(
            f"Val accuracy:     {metrics['accuracy']:.4f}"
        )
        print(
            f"Val macro P:      "
            f"{metrics['macro_precision']:.4f}"
        )
        print(
            f"Val macro R:      "
            f"{metrics['macro_recall']:.4f}"
        )
        print(
            f"Val macro F1:     "
            f"{metrics['macro_f1']:.4f}"
        )
        print("Confusion matrix:")
        print(
            metrics["confusion_matrix"]
        )

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if (
            metrics["macro_f1"]
            > best_val_f1
        ):

            best_val_f1 = (
                metrics["macro_f1"]
            )

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),
                    "epoch": epoch,
                    "val_macro_f1":
                        best_val_f1,
                    "model_name":
                        MODEL_NAME,
                    "fusion_dim":
                        model.fusion_dim,
                    "max_length":
                        MAX_LENGTH,
                    "fgm_epsilon":
                        FGM_EPSILON,
                    "source_feature_columns":
                        source_feature_columns,
                    "confidence_features": [
                        "best_reranker",
                        "best_faiss",
                        "mean_reranker",
                        "passages_above_m4",
                        "score_gap",
                    ],
                },
                BEST_MODEL_PATH,
            )

            print(
                "New best checkpoint saved:",
                BEST_MODEL_PATH,
            )

    print("\n" + "=" * 70)
    print("FGM TRAINING COMPLETE")
    print("=" * 70)
    print(
        f"Best validation macro-F1: "
        f"{best_val_f1:.4f}"
    )
    print(
        f"Checkpoint: "
        f"{BEST_MODEL_PATH}"
    )
    print("Test set was NOT used.")
