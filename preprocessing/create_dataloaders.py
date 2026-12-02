"""Build and smoke-test tokenized PyTorch DataLoaders. Run from project root:
python preprocessing/create_dataloaders.py
"""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
SPLIT_DIR=ROOT/"data/processed/splits"
FEATURE_FILE=ROOT/"data/processed/source_features_numeric.csv"
MANIFEST=ROOT/"data/processed/source_feature_columns.txt"
MODEL="bert-base-uncased"
MAX_LENGTH=256
BATCH_SIZE=2
SEED=42
SPLITS=("train","validation","test")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class ArticleSourceDataset(Dataset):
    def __init__(self, df, tokenizer, text_col, feature_cols):
        self.df=df.reset_index(drop=True)
        self.tokenizer=tokenizer; self.text_col=text_col; self.feature_cols=feature_cols
        self.texts=self.df[text_col].fillna("").astype(str).tolist()
        if any(not x.strip() for x in self.texts): raise ValueError("Empty text found in split.")
        y=pd.to_numeric(self.df["label"],errors="coerce")
        if y.isna().any() or not set(y.unique()).issubset({0,1}): raise ValueError("Labels must be 0/1.")
        self.labels=y.astype("int64").to_numpy()
        self.features=self.df[feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(self.features).all(): raise ValueError("Non-finite source feature.")
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        enc=self.tokenizer(self.texts[i],truncation=True,padding="max_length",
                           max_length=MAX_LENGTH,return_tensors="pt")
        return {"input_ids":enc["input_ids"].squeeze(0),
                "attention_mask":enc["attention_mask"].squeeze(0),
                "source_features":torch.tensor(self.features[i],dtype=torch.float32),
                "labels":torch.tensor(self.labels[i],dtype=torch.long),
                "id":str(self.df.iloc[i]["id"])}

def main():
    seed_all(SEED)
    if not SPLIT_DIR.exists(): raise FileNotFoundError(f"Missing {SPLIT_DIR}; create splits first.")
    feat=pd.read_csv(FEATURE_FILE)
    if "id" not in feat: raise ValueError("Feature table needs id column.")
    cols=[x.strip() for x in MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()] if MANIFEST.exists() else [c for c in feat if c!="id"]
    missing=[c for c in cols if c not in feat]
    if missing: raise ValueError(f"Missing feature columns: {missing}")
    feat=feat[["id"]+cols].copy(); feat["id"]=feat.id.astype(str)
    if feat.id.duplicated().any(): raise ValueError("Duplicate IDs in numeric feature table.")
    for c in cols: feat[c]=pd.to_numeric(feat[c],errors="coerce")
    if feat[cols].isna().any().any(): raise ValueError("Missing/non-numeric values in numeric feature table.")
    tok=AutoTokenizer.from_pretrained(MODEL,use_fast=True)
    datasets={}; loaders={}; idsets={}
    for split in SPLITS:
        path=SPLIT_DIR/f"{split}.csv"
        df=pd.read_csv(path); df["id"]=df.id.astype(str)
        text_col=next((c for c in ("text","article_text","content") if c in df),None)
        if text_col is None: raise ValueError(f"No text column in {path.name}")
        df=df.drop(columns=[c for c in cols if c in df])
        df=df.merge(feat,on="id",how="left",validate="one_to_one",indicator=True)
        if (df["_merge"]!="both").any(): raise ValueError(f"Unmatched source features in {split}")
        df=df.drop(columns="_merge")
        datasets[split]=ArticleSourceDataset(df,tok,text_col,cols)
        loaders[split]=DataLoader(datasets[split],batch_size=BATCH_SIZE,
                                  shuffle=(split=="train"),num_workers=0,
                                  pin_memory=torch.cuda.is_available())
        idsets[split]=set(df.id)
    for i,a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if idsets[a]&idsets[b]: raise ValueError(f"ID overlap: {a}/{b}")
    batch=next(iter(loaders["train"]))
    print("="*58+"\nDATALOADER CHECK COMPLETE\n"+"="*58)
    print(f"Tokenizer: {MODEL}; max_length={MAX_LENGTH}; batch_size={BATCH_SIZE}")
    print(f"Source feature count: {len(cols)}")
    print("Feature columns:",cols)
    for s in SPLITS:
        y=datasets[s].labels
        print(f"{s}: rows={len(y)}, real={int((y==1).sum())}, fake={int((y==0).sum())}, batches={len(loaders[s])}")
    print("First train batch shapes:")
    for k,v in batch.items():
        if torch.is_tensor(v): print(f"  {k}: {tuple(v.shape)}")
    print("ID overlap check: passed. Model training has not started.")

if __name__=="__main__": main()
