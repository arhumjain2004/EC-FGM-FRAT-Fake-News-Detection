"""FGM text-only BERT training with per-microbatch clean-gradient attack direction.
Run from project root: python -m training.train_fgm_baseline
FGM only; paper-specific FRAT is not included.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/splits/train.csv"
VAL = ROOT / "data/processed/splits/validation.csv"
CKPT = ROOT / "checkpoints/fgm_text_only_best.pt"
HISTORY = ROOT / "results/fgm_text_only_history.csv"
CONFIG = ROOT / "checkpoints/fgm_text_only_config.json"
EMBED_NAME = "bert.embeddings.word_embeddings.weight"

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def text_column(df):
    for c in ("text", "article_text", "content"):
        if c in df.columns: return c
    raise ValueError(f"No text/article_text/content column in {list(df.columns)}")

class NewsDataset(Dataset):
    def __init__(self, path, tok, max_len):
        df = pd.read_csv(path)
        if "label" not in df: raise ValueError(f"Missing label in {path}")
        c = text_column(df); df = df.dropna(subset=["label"]).reset_index(drop=True)
        self.texts = df[c].fillna("").astype(str).tolist()
        self.labels = df.label.astype(int).tolist()
        if not set(self.labels).issubset({0,1}): raise ValueError("Labels must be 0=FAKE, 1=REAL")
        self.tok, self.max_len = tok, max_len
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        x = self.tok(self.texts[i], truncation=True, padding="max_length",
                     max_length=self.max_len, return_tensors="pt")
        return {"input_ids":x["input_ids"].squeeze(0),
                "attention_mask":x["attention_mask"].squeeze(0),
                "labels":torch.tensor(self.labels[i],dtype=torch.long)}

class FGM:
    def __init__(self, model, epsilon): self.model, self.epsilon, self.backup = model, epsilon, {}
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
            if name in self.backup: param.data.copy_(self.backup[name])
        self.backup.clear()

def evaluate(model, loader, device, amp):
    model.eval(); losses=[]; yt=[]; yp=[]
    with torch.no_grad():
        for b in loader:
            ids=b["input_ids"].to(device); mask=b["attention_mask"].to(device); y=b["labels"].to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                out=model(input_ids=ids,attention_mask=mask,labels=y)
            losses.append(out.loss.item()); yt.extend(y.cpu().tolist()); yp.extend(out.logits.argmax(1).cpu().tolist())
    return float(np.mean(losses)), accuracy_score(yt,yp), f1_score(yt,yp,average="macro",zero_division=0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model-name",default="bert-base-uncased"); ap.add_argument("--max-length",type=int,default=256)
    ap.add_argument("--batch-size",type=int,default=2); ap.add_argument("--grad-accum",type=int,default=4)
    ap.add_argument("--epochs",type=int,default=3); ap.add_argument("--lr",type=float,default=3e-6)
    ap.add_argument("--weight-decay",type=float,default=.01); ap.add_argument("--epsilon",type=float,default=.8)
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--log-every",type=int,default=500)
    ap.add_argument("--no-amp",action="store_true"); a=ap.parse_args()
    if a.grad_accum < 1: raise ValueError("--grad-accum must be >= 1")
    seed_all(a.seed)
    if not TRAIN.exists() or not VAL.exists(): raise FileNotFoundError("Expected train/validation CSVs in data/processed/splits")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp=device.type=="cuda" and not a.no_amp
    print(f"Device={device}; AMP={amp}; epsilon={a.epsilon}; labels 0=FAKE, 1=REAL")
    tok=AutoTokenizer.from_pretrained(a.model_name)
    tr=DataLoader(NewsDataset(TRAIN,tok,a.max_length),batch_size=a.batch_size,shuffle=True,num_workers=0)
    va=DataLoader(NewsDataset(VAL,tok,a.max_length),batch_size=a.batch_size,shuffle=False,num_workers=0)
    model=AutoModelForSequenceClassification.from_pretrained(a.model_name,num_labels=2).to(device)
    params=dict(model.named_parameters())
    if EMBED_NAME not in params: raise RuntimeError(f"Expected {EMBED_NAME} not found")
    embed=params[EMBED_NAME]; fgm=FGM(model,a.epsilon)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    steps=((len(tr)+a.grad_accum-1)//a.grad_accum)*a.epochs
    sched=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    ROOT.joinpath("checkpoints").mkdir(exist_ok=True); ROOT.joinpath("results").mkdir(exist_ok=True)
    cfg=vars(a).copy(); cfg.update(method="text-only BERT + FGM; FRAT excluded",
        attack_gradient="current microbatch clean-loss embedding gradient",
        label_mapping={"0":"FAKE","1":"REAL"},effective_batch_size=a.batch_size*a.grad_accum)
    CONFIG.write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    best=-1.; hist=[]
    for epoch in range(1,a.epochs+1):
        model.train(); opt.zero_grad(set_to_none=True); total=0.; start=time.time()
        for step,b in enumerate(tr,1):
            ids=b["input_ids"].to(device); mask=b["attention_mask"].to(device); y=b["labels"].to(device)
            with torch.autocast(device_type=device.type,enabled=amp):
                clean=model(input_ids=ids,attention_mask=mask,labels=y).loss
            # Isolate current microbatch gradient for the attack; do not use accumulated .grad.
            g=torch.autograd.grad(clean,embed,retain_graph=True,create_graph=False)[0].detach()
            scaler.scale(clean/a.grad_accum).backward()
            try:
                fgm.attack(g)
                with torch.autocast(device_type=device.type,enabled=amp):
                    adv=model(input_ids=ids,attention_mask=mask,labels=y).loss
                scaler.scale(adv/a.grad_accum).backward()
            finally: fgm.restore()
            total+=clean.detach().item()
            if step%a.log_every==0 or step==len(tr):
                print(f"Epoch {epoch}/{a.epochs} step {step}/{len(tr)} mean_clean_loss={total/step:.4f}")
            if step%a.grad_accum==0 or step==len(tr):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        tl=total/len(tr); vl,acc,mf1=evaluate(model,va,device,amp); elapsed=time.time()-start
        hist.append(dict(epoch=epoch,train_loss=tl,val_loss=vl,val_accuracy=acc,val_macro_f1=mf1,seconds=elapsed))
        pd.DataFrame(hist).to_csv(HISTORY,index=False)
        print(f"Epoch {epoch}: train_loss={tl:.4f}; val_loss={vl:.4f}; val_acc={acc:.4f}; val_macro_f1={mf1:.4f}; seconds={elapsed:.1f}")
        if mf1>best:
            best=mf1; torch.save(dict(model_state_dict=model.state_dict(),epoch=epoch,
                best_validation_macro_f1=best,config=cfg),CKPT)
            print(f"Saved best FGM checkpoint (validation macro-F1={best:.4f})")
    print(f"Training complete. Best checkpoint: {CKPT}; history: {HISTORY}")
    print("Test split was not loaded or used for model selection.")

if __name__=="__main__": main()
