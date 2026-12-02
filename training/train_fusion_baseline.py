"""Train the BERT + source-credibility fusion baseline.

Copy to training/train_fusion_baseline.py and run from project root:
    python training/train_fusion_baseline.py

Uses the existing split CSVs and numeric source feature table. No external test
sets are used for training or validation. Best checkpoint is selected by
validation macro-F1. This is the clean baseline before FGM/FRAT is introduced.
"""
from pathlib import Path
import json, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from models.fusion_model import BertSourceFusionClassifier

ROOT=Path(__file__).resolve().parents[1]
SPLIT_DIR=ROOT/"data/processed/splits"
FEATURE_FILE=ROOT/"data/processed/source_features_numeric.csv"
MANIFEST=ROOT/"data/processed/source_feature_columns.txt"
OUT_DIR=ROOT/"checkpoints"
RESULT_DIR=ROOT/"results"
MODEL_NAME="bert-base-uncased"
MAX_LENGTH=256
BATCH_SIZE=2
GRAD_ACCUM=4
EPOCHS=3
LEARNING_RATE=3e-6
WEIGHT_DECAY=0.01
WARMUP_RATIO=0.1
NUM_WORKERS=0
SEED=42
USE_AMP=True

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class ArticleSourceDataset(Dataset):
    def __init__(self, df, tokenizer, text_col, feature_cols):
        self.df=df.reset_index(drop=True); self.tokenizer=tokenizer
        self.texts=self.df[text_col].fillna("").astype(str).tolist()
        if any(not t.strip() for t in self.texts): raise ValueError("Empty article text in split.")
        labels=pd.to_numeric(self.df["label"],errors="coerce")
        if labels.isna().any() or not set(labels.unique()).issubset({0,1}):
            raise ValueError("Labels must be binary 0/1.")
        self.labels=labels.astype("int64").to_numpy()
        self.features=self.df[feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(self.features).all(): raise ValueError("Non-finite source features.")
    def __len__(self): return len(self.texts)
    def __getitem__(self,i):
        enc=self.tokenizer(self.texts[i],truncation=True,padding="max_length",
                           max_length=MAX_LENGTH,return_tensors="pt")
        return {"input_ids":enc["input_ids"].squeeze(0),
                "attention_mask":enc["attention_mask"].squeeze(0),
                "source_features":torch.tensor(self.features[i],dtype=torch.float32),
                "labels":torch.tensor(self.labels[i],dtype=torch.long)}

def load_data(tokenizer):
    feat=pd.read_csv(FEATURE_FILE)
    if "id" not in feat: raise ValueError("Numeric feature table requires id.")
    cols=[x.strip() for x in MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()] if MANIFEST.exists() else [c for c in feat if c!="id"]
    if not cols or any(c not in feat for c in cols): raise ValueError("Feature manifest/table mismatch.")
    feat=feat[["id"]+cols].copy(); feat["id"]=feat.id.astype(str)
    if feat.id.duplicated().any(): raise ValueError("Duplicate feature IDs.")
    for c in cols: feat[c]=pd.to_numeric(feat[c],errors="coerce")
    if feat[cols].isna().any().any(): raise ValueError("Missing/non-numeric source features.")
    loaders={}
    ids={}
    for split in ("train","validation"):
        df=pd.read_csv(SPLIT_DIR/f"{split}.csv")
        if "id" not in df or "label" not in df: raise ValueError(f"{split} split missing id/label.")
        text_col=next((c for c in ("text","article_text","content") if c in df),None)
        if text_col is None: raise ValueError(f"No text column in {split}.")
        df["id"]=df.id.astype(str)
        df=df.drop(columns=[c for c in cols if c in df])
        df=df.merge(feat,on="id",how="left",validate="one_to_one",indicator=True)
        if (df["_merge"]!="both").any(): raise ValueError(f"Unmatched source features in {split}.")
        df=df.drop(columns="_merge")
        ds=ArticleSourceDataset(df,tokenizer,text_col,cols)
        loaders[split]=DataLoader(ds,batch_size=BATCH_SIZE,shuffle=(split=="train"),
                                  num_workers=NUM_WORKERS,pin_memory=torch.cuda.is_available())
        ids[split]=set(df.id)
    if ids["train"] & ids["validation"]: raise ValueError("Train/validation ID overlap.")
    return loaders,cols

def score_predictions(y_true,y_pred):
    precision,recall,f1,_=precision_recall_fscore_support(
        y_true,y_pred,average="macro",zero_division=0)
    return {"accuracy":float(accuracy_score(y_true,y_pred)),
            "macro_precision":float(precision),"macro_recall":float(recall),
            "macro_f1":float(f1),
            "confusion_matrix_labels_0_1":confusion_matrix(y_true,y_pred,labels=[0,1]).tolist()}

def evaluate(model,loader,device,amp_enabled):
    model.eval(); losses=[]; ys=[]; preds=[]
    criterion=nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            ids=batch["input_ids"].to(device,non_blocking=True)
            mask=batch["attention_mask"].to(device,non_blocking=True)
            src=batch["source_features"].to(device,non_blocking=True)
            labels=batch["labels"].to(device,non_blocking=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp_enabled):
                out=model(ids,mask,src)
                loss=criterion(out["logits"],labels)
            losses.append(loss.item()); preds.extend(out["logits"].argmax(1).cpu().tolist())
            ys.extend(labels.cpu().tolist())
    metrics=score_predictions(ys,preds); metrics["loss"]=float(np.mean(losses))
    return metrics

def main():
    seed_all(SEED)
    OUT_DIR.mkdir(parents=True,exist_ok=True); RESULT_DIR.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled=bool(USE_AMP and device.type=="cuda")
    print(f"Device: {device}; AMP: {amp_enabled}")
    if device.type=="cuda": print(f"GPU: {torch.cuda.get_device_name(0)}")
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,use_fast=True)
    loaders,feature_cols=load_data(tokenizer)
    print(f"Feature columns ({len(feature_cols)}): {feature_cols}")
    print(f"Train batches: {len(loaders['train'])}; validation batches: {len(loaders['validation'])}")
    model=BertSourceFusionClassifier(model_name=MODEL_NAME,source_feature_dim=len(feature_cols),
                                     source_hidden_dim=32,dropout=0.1).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    updates_per_epoch=(len(loaders["train"])+GRAD_ACCUM-1)//GRAD_ACCUM
    total_steps=updates_per_epoch*EPOCHS
    warmup_steps=int(total_steps*WARMUP_RATIO)
    def lr_lambda(step):
        if step<warmup_steps: return float(step+1)/max(1,warmup_steps)
        return max(0.0,float(total_steps-step)/max(1,total_steps-warmup_steps))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda)
    scaler=torch.amp.GradScaler("cuda",enabled=amp_enabled)
    criterion=nn.CrossEntropyLoss()
    best_f1=-1.0; history=[]
    config={"model_name":MODEL_NAME,"max_length":MAX_LENGTH,"batch_size":BATCH_SIZE,
            "gradient_accumulation_steps":GRAD_ACCUM,"epochs":EPOCHS,
            "learning_rate":LEARNING_RATE,"weight_decay":WEIGHT_DECAY,
            "warmup_ratio":WARMUP_RATIO,"seed":SEED,"source_feature_columns":feature_cols,
            "fusion_dim":768+32,"selection_metric":"validation_macro_f1"}
    (OUT_DIR/"fusion_baseline_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    for epoch in range(1,EPOCHS+1):
        model.train(); running=[]; optimizer.zero_grad(set_to_none=True)
        start=time.time()
        for step,batch in enumerate(loaders["train"],start=1):
            ids=batch["input_ids"].to(device,non_blocking=True)
            mask=batch["attention_mask"].to(device,non_blocking=True)
            src=batch["source_features"].to(device,non_blocking=True)
            labels=batch["labels"].to(device,non_blocking=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp_enabled):
                out=model(ids,mask,src,labels)
                loss=out["loss"]/GRAD_ACCUM
            scaler.scale(loss).backward()
            running.append(float(loss.detach().item()*GRAD_ACCUM))
            if step%GRAD_ACCUM==0 or step==len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if step%500==0:
                print(f"Epoch {epoch}/{EPOCHS} step {step}/{len(loaders['train'])} "
                      f"mean_loss={np.mean(running[-100:]):.4f}",flush=True)
        val=evaluate(model,loaders["validation"],device,amp_enabled)
        row={"epoch":epoch,"train_loss":float(np.mean(running)),**{f"val_{k}":v for k,v in val.items()},
             "epoch_seconds":round(time.time()-start,1)}
        history.append(row)
        print(f"Epoch {epoch}: train_loss={row['train_loss']:.4f}; "
              f"val_loss={val['loss']:.4f}; val_acc={val['accuracy']:.4f}; "
              f"val_macro_f1={val['macro_f1']:.4f}; seconds={row['epoch_seconds']}",flush=True)
        if val["macro_f1"]>best_f1:
            best_f1=val["macro_f1"]
            torch.save({"epoch":epoch,"model_state_dict":model.state_dict(),
                        "optimizer_state_dict":optimizer.state_dict(),
                        "validation_metrics":val,"config":config},
                       OUT_DIR/"fusion_baseline_best.pt")
            print(f"Saved new best checkpoint (validation macro-F1={best_f1:.4f}).",flush=True)
        pd.DataFrame(history).to_csv(RESULT_DIR/"fusion_baseline_history.csv",index=False)
    print("Training complete. Best checkpoint:",OUT_DIR/"fusion_baseline_best.pt")
    print("History:",RESULT_DIR/"fusion_baseline_history.csv")
    print("Note: test split was not evaluated or used for model selection.")

if __name__=="__main__": main()
