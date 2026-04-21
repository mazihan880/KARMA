from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModel


class KarmaDataset(Dataset):
    def __init__(self, rows: List[Dict], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        row = self.rows[idx]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        encoded["labels"] = int(row["label"])
        encoded["regime_id"] = int(row.get("regime_id", 0))
        encoded["evidence_score"] = float(row.get("evidence_score", 0.0))
        encoded["error_label"] = int(row.get("error_label", 0))
        encoded["base_uid"] = row.get("base_uid", row["uid"])
        encoded["uid"] = row["uid"]
        return encoded


class KarmaCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        base_uids = [item.pop("base_uid") for item in features]
        uids = [item.pop("uid") for item in features]
        labels = torch.tensor([item.pop("labels") for item in features], dtype=torch.float32)
        regime_id = torch.tensor([item.pop("regime_id") for item in features], dtype=torch.long)
        evidence_score = torch.tensor([item.pop("evidence_score") for item in features], dtype=torch.float32)
        error_label = torch.tensor([item.pop("error_label") for item in features], dtype=torch.float32)
        batch = self.tokenizer.pad(features, return_tensors="pt")
        batch["labels"] = labels
        batch["regime_id"] = regime_id
        batch["evidence_score"] = evidence_score
        batch["error_label"] = error_label
        batch["base_uids"] = base_uids
        batch["uids"] = uids
        return batch


class FullKARMAModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_regimes: int = 5,
        dropout: float = 0.1,
        use_uniform_regime: bool = False,
        disable_evidence_head: bool = False,
        disable_reliability_head: bool = False,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.num_regimes = num_regimes
        self.use_uniform_regime = use_uniform_regime
        self.disable_evidence_head = disable_evidence_head
        self.disable_reliability_head = disable_reliability_head
        self.dropout = nn.Dropout(dropout)
        self.regime_head = nn.Linear(hidden, num_regimes)
        self.evidence_head = nn.Linear(hidden, 1)
        self.experts = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(num_regimes)])
        self.reliability_mlp = nn.Sequential(
            nn.Linear(hidden + 3, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def _pool(self, outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return summed / denom

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(self._pool(outputs, attention_mask))
        regime_logits = self.regime_head(pooled)
        if self.use_uniform_regime:
            regime_probs = torch.full_like(regime_logits, 1.0 / self.num_regimes)
        else:
            regime_probs = torch.softmax(regime_logits, dim=-1)
        expert_logits = torch.cat([expert(pooled) for expert in self.experts], dim=-1)
        veracity_logits = (regime_probs * expert_logits).sum(dim=-1)
        if self.disable_evidence_head:
            evidence_pred = torch.zeros_like(veracity_logits)
        else:
            evidence_pred = self.evidence_head(pooled).squeeze(-1)
        veracity_prob = torch.sigmoid(veracity_logits)
        regime_entropy = -(regime_probs * torch.log(regime_probs.clamp_min(1e-6))).sum(dim=-1)
        margin = torch.abs(veracity_prob - 0.5)
        reliability_input = torch.cat(
            [pooled, evidence_pred.unsqueeze(-1), regime_entropy.unsqueeze(-1), margin.unsqueeze(-1)],
            dim=-1,
        )
        if self.disable_reliability_head:
            reliability_prob = 1.0 - torch.maximum(veracity_prob, 1.0 - veracity_prob)
            reliability_logits = torch.logit(reliability_prob.clamp(1e-6, 1.0 - 1e-6))
        else:
            reliability_logits = self.reliability_mlp(reliability_input).squeeze(-1)
            reliability_prob = torch.sigmoid(reliability_logits)
        return {
            "pooled": pooled,
            "regime_logits": regime_logits,
            "regime_probs": regime_probs,
            "expert_logits": expert_logits,
            "veracity_logits": veracity_logits,
            "veracity_prob": veracity_prob,
            "evidence_pred": evidence_pred,
            "reliability_logits": reliability_logits,
            "reliability_prob": reliability_prob,
        }


def compute_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    regime_ids: torch.Tensor,
    base_uids: List[str],
    margin: float = 0.2,
) -> torch.Tensor:
    if embeddings.size(0) < 3:
        return embeddings.new_tensor(0.0)
    embeds = F.normalize(embeddings, dim=-1)
    losses = []
    for idx in range(embeds.size(0)):
        positives = [
            j
            for j in range(embeds.size(0))
            if j != idx and base_uids[j] == base_uids[idx] and regime_ids[j] != regime_ids[idx]
        ]
        negatives = [j for j in range(embeds.size(0)) if labels[j] != labels[idx]]
        if not positives or not negatives:
            continue
        pos = positives[0]
        neg = negatives[0]
        pos_dist = 1.0 - F.cosine_similarity(embeds[idx].unsqueeze(0), embeds[pos].unsqueeze(0)).squeeze(0)
        neg_dist = 1.0 - F.cosine_similarity(embeds[idx].unsqueeze(0), embeds[neg].unsqueeze(0)).squeeze(0)
        losses.append(F.relu(margin + pos_dist - neg_dist))
    if not losses:
        return embeds.new_tensor(0.0)
    return torch.stack(losses).mean()
