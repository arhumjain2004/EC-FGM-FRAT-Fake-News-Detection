import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data/processed/splits/validation.csv"
CKPT = ROOT / "checkpoints/frat_text_only_v5_best.pt"
CONFIG = ROOT / "checkpoints/frat_text_only_config.json"

import json
config = json.loads(CONFIG.read_text(encoding="utf-8"))

df = pd.read_csv(VAL)
text_col = next(c for c in ("text", "article_text", "content") if c in df.columns)
df = df.dropna(subset=["label"]).reset_index(drop=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
model = AutoModelForSequenceClassification.from_pretrained(
    config["model_name"], num_labels=2
)

checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device).eval()

y_true, y_pred = [], []
batch_size = 8

with torch.no_grad():
    for start in range(0, len(df), batch_size):
        batch = df.iloc[start:start + batch_size]
        texts = batch[text_col].fillna("").astype(str).tolist()
        labels = batch["label"].astype(int).tolist()

        inputs = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=config["max_length"],
            return_tensors="pt",
        ).to(device)

        predictions = model(**inputs).logits.argmax(dim=1).cpu().tolist()
        y_true.extend(labels)
        y_pred.extend(predictions)

print("True label counts:", pd.Series(y_true).value_counts().sort_index().to_dict())
print("Predicted label counts:", pd.Series(y_pred).value_counts().sort_index().to_dict())
print("\nConfusion matrix (rows=true, columns=predicted; 0=FAKE, 1=REAL):")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
print("\nClassification report:")
print(classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=["FAKE", "REAL"],
    zero_division=0,
))