"""BERT + source-credibility fusion classifier for EC-FGM-FRAT.

Place at models/fusion_model.py. This is the clean baseline fusion model;
FGM/FRAT training is added in a later step.
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class BertSourceFusionClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        source_feature_dim: int = 12,
        source_hidden_dim: int = 32,
        classifier_hidden_dim: int = 256,
        num_labels: int = 2,
        dropout: float = 0.1,
        freeze_bert: bool = False,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        bert_dim = int(self.bert.config.hidden_size)
        self.source_feature_dim = source_feature_dim
        self.source_hidden_dim = source_hidden_dim
        self.fusion_dim = bert_dim + source_hidden_dim

        self.source_encoder = nn.Sequential(
            nn.Linear(source_feature_dim, source_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.fusion_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_labels),
        )
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask, source_features, labels=None):
        if source_features.ndim != 2:
            raise ValueError("source_features must have shape [batch_size, feature_dim].")
        if source_features.shape[1] != self.source_feature_dim:
            raise ValueError(
                f"Expected {self.source_feature_dim} source features, "
                f"got {source_features.shape[1]}."
            )

        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        # BERT's first-token representation ([CLS]) is used as the article vector.
        article_vector = bert_outputs.last_hidden_state[:, 0, :]
        source_vector = self.source_encoder(source_features.float())
        fused_vector = torch.cat((article_vector, source_vector), dim=1)
        logits = self.classifier(fused_vector)

        result = {
            "logits": logits,
            "article_vector": article_vector,
            "source_vector": source_vector,
            "fused_vector": fused_vector,
        }
        if labels is not None:
            result["loss"] = nn.CrossEntropyLoss()(logits, labels.long())
        return result


if __name__ == "__main__":
    # Lightweight shape test; uses a tiny random token batch but loads BERT weights.
    model = BertSourceFusionClassifier()
    model.eval()
    batch_size, seq_len, feature_dim = 2, 32, 12
    input_ids = torch.randint(0, model.bert.config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones_like(input_ids)
    source_features = torch.randn(batch_size, feature_dim)
    labels = torch.tensor([1, 0])
    with torch.no_grad():
        out = model(input_ids, attention_mask, source_features, labels)
    print("Fusion model smoke test passed.")
    for key in ("article_vector", "source_vector", "fused_vector", "logits", "loss"):
        value = out[key]
        print(f"{key}: {tuple(value.shape) if value.ndim else value.item():}")
    assert out["article_vector"].shape == (batch_size, 768)
    assert out["source_vector"].shape == (batch_size, 32)
    assert out["fused_vector"].shape == (batch_size, 800)
    assert out["logits"].shape == (batch_size, 2)
