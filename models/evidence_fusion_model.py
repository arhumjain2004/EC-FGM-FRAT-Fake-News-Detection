import torch
import torch.nn as nn
from transformers import AutoModel


class BertEvidenceSourceFusionClassifier(nn.Module):
    """
    Fusion model:
        BERT article representation: 768
        Evidence representation:     384
        Source features:              12 -> 32
        Retrieval confidence:          5 -> 16

    Fusion:
        768 + 64 + 32 + 16 = 880
        -> classifier -> 2 labels
    """

    def __init__(
        self,
        model_name="bert-base-uncased",
        source_feature_dim=12,
        source_hidden_dim=32,
        evidence_input_dim=384,
        evidence_hidden_dim=64,
        confidence_feature_dim=5,
        confidence_hidden_dim=16,
        classifier_hidden_dim=256,
        num_labels=2,
        dropout=0.2,
    ):
        super().__init__()

        # Article encoder
        self.bert = AutoModel.from_pretrained(model_name)
        bert_dim = int(self.bert.config.hidden_size)

        # Source metadata encoder
        self.source_encoder = nn.Sequential(
            nn.Linear(source_feature_dim, source_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Evidence embedding encoder
        self.evidence_encoder = nn.Sequential(
            nn.Linear(evidence_input_dim, evidence_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Retrieval-confidence encoder
        self.confidence_encoder = nn.Sequential(
            nn.Linear(confidence_feature_dim, confidence_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Final fusion
        self.fusion_dim = (
            bert_dim
            + evidence_hidden_dim
            + source_hidden_dim
            + confidence_hidden_dim
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.fusion_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_labels),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        evidence_embedding,
        source_features,
        confidence_features,
        labels=None,
    ):
        # BERT article representation
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        article_vector = bert_outputs.last_hidden_state[:, 0, :]

        # Evidence representation
        evidence_vector = self.evidence_encoder(
            evidence_embedding.float()
        )

        # Source representation
        source_vector = self.source_encoder(
            source_features.float()
        )

        # Retrieval confidence representation
        confidence_vector = self.confidence_encoder(
            confidence_features.float()
        )

        # Concatenate all modalities
        fused_vector = torch.cat(
            (
                article_vector,
                evidence_vector,
                source_vector,
                confidence_vector,
            ),
            dim=1,
        )

        logits = self.classifier(fused_vector)

        result = {
            "logits": logits,
            "article_vector": article_vector,
            "evidence_vector": evidence_vector,
            "source_vector": source_vector,
            "confidence_vector": confidence_vector,
            "fused_vector": fused_vector,
        }

        if labels is not None:
            result["loss"] = nn.CrossEntropyLoss()(
                logits,
                labels.long(),
            )

        return result
