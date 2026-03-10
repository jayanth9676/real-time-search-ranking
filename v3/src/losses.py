"""
src/losses.py - Composite training losses for SwiggyRanker v1.0

Three loss components combined into a single SOTALoss:

1. InBatchInfoNCELoss
   Standard in-batch contrastive loss. Full batch acts as negative pool.
   Temperature τ=0.07 following SimCLR / DPR best practice.
   Reference: Karpukhin et al. 2020 (DPR), Chen et al. 2020 (SimCLR)

2. MultiPositiveInfoNCELoss
   When multiple samples in a batch share the same target entity (due to
   augmentation), treats ALL of them as positives simultaneously.
   Prevents false negatives which can collapse bi-encoder training.
   Reference: Sidiropoulos & Kanoulas 2024, ECIR (arXiv:2403.10939)

3. SelfTeachingKLLoss
   Clean query embeddings act as a soft teacher for noisy/augmented
   query embeddings. KL-divergence between their similarity distributions
   forces the model to produce consistent embeddings under noise.
   Reference: Zhuang & Zuccon 2022, SIGIR (arXiv:2204.00716)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class InBatchInfoNCELoss(nn.Module):
    """
    In-batch InfoNCE (NT-Xent) contrastive loss.

    For each query q_i, positive p_i, and all other p_j (j≠i) as negatives:
        loss_i = -log( exp(q_i·p_i/τ) / Σ_j exp(q_i·p_j/τ) )

    Includes optional hard negative embeddings concatenated to the denominator.

    Args:
        temperature: softmax temperature τ, lower = sharper distribution
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query_emb: torch.Tensor,       # (B, D) — normalized
        positive_emb: torch.Tensor,    # (B, D) — normalized
        negative_emb: Optional[torch.Tensor] = None,  # (B, N, D) — normalized
    ) -> torch.Tensor:
        B = query_emb.size(0)

        # Similarity with all positives in batch (B, B)
        sim_matrix = torch.mm(query_emb, positive_emb.t()) / self.temperature

        # Optionally add explicit hard negatives
        if negative_emb is not None and negative_emb.size(1) > 0:
            # (B, N) scores against hard negatives
            neg_sim = torch.bmm(
                query_emb.unsqueeze(1),          # (B, 1, D)
                negative_emb.transpose(1, 2),    # (B, D, N)
            ).squeeze(1) / self.temperature      # (B, N)
            # Expand sim_matrix with hard negatives in the denominator
            # Targets: column i is positive for row i
            logits = torch.cat([sim_matrix, neg_sim], dim=1)  # (B, B+N)
        else:
            logits = sim_matrix

        # Diagonal = positive pairs
        labels = torch.arange(B, device=query_emb.device)
        return F.cross_entropy(logits, labels)


class MultiPositiveInfoNCELoss(nn.Module):
    """
    Multi-positive variant of InfoNCE.

    When a batch contains multiple variants of the same entity
    (e.g., 'chicken biryani', 'chiken biryni', 'chicken birani'),
    all share the target entity and are treated as mutual positives.

    The positive_mask (B, B) is True where samples share the same target.

    Loss for each query i:
        loss_i = -log( Σ_{j: mask[i,j]} exp(sim[i,j]/τ) / Σ_all exp(sim[i,k]/τ) )
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query_emb: torch.Tensor,        # (B, D)
        positive_emb: torch.Tensor,     # (B, D)
        positive_mask: torch.Tensor,    # (B, B) bool — True where same entity
    ) -> torch.Tensor:
        sim_raw = torch.mm(query_emb, positive_emb.t()) / self.temperature  # (B, B)

        # Masked sim (diagonal excluded) used ONLY for denominator
        eye = torch.eye(sim_raw.size(0), device=sim_raw.device, dtype=torch.bool)
        sim_masked = sim_raw.masked_fill(eye, -1e9)

        log_denominator = torch.logsumexp(sim_masked, dim=1)  # (B,)

        # For each row, sum log-softmax over all positives
        losses = []
        for i in range(sim_raw.size(0)):
            pos_indices = positive_mask[i].nonzero(as_tuple=True)[0]
            pos_indices = pos_indices[pos_indices != i]  # exclude self
            if len(pos_indices) == 0:
                # No off-diagonal positives → use diagonal (standard InfoNCE fallback)
                pos_score = sim_raw[i, i]           # ← use UNMASKED value
            else:
                pos_score = torch.logsumexp(sim_raw[i, pos_indices], dim=0)
            loss_i = -(pos_score - log_denominator[i])
            losses.append(loss_i)

        return torch.stack(losses).mean()


class SelfTeachingKLLoss(nn.Module):
    """
    Self-Teaching KL divergence loss.

    Clean query embeddings produce a soft similarity distribution over
    the document index. Noisy (typoed/hinglish) queries are trained to
    match this distribution via KL divergence.

    teacher_logits = clean_emb @ all_embs.T / τ  (soft targets)
    student_logits = noisy_emb @ all_embs.T / τ
    loss = KL(softmax(teacher) || log_softmax(student))

    Reference: Zhuang & Zuccon 2022 (SIGIR, arXiv:2204.00716)
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.kl = nn.KLDivLoss(reduction="batchmean", log_target=False)

    def forward(
        self,
        clean_emb: torch.Tensor,   # (B, D) — embeddings of clean queries
        noisy_emb: torch.Tensor,   # (B, D) — embeddings of noisy/augmented queries
        doc_emb: torch.Tensor,     # (M, D) — document embeddings (reference distribution)
    ) -> torch.Tensor:
        if clean_emb.size(0) == 0 or noisy_emb.size(0) == 0:
            return torch.tensor(0.0, device=clean_emb.device)

        with torch.no_grad():
            teacher_logits = torch.mm(clean_emb, doc_emb.t()) / self.temperature
            teacher_probs  = F.softmax(teacher_logits, dim=-1)   # (B, M)

        student_logits = torch.mm(noisy_emb, doc_emb.t()) / self.temperature
        student_log    = F.log_softmax(student_logits, dim=-1)   # (B, M)

        return self.kl(student_log, teacher_probs)


class CombinedLoss(nn.Module):
    """
    Composite loss = λ1·InfoNCE + λ2·MultiPositive + λ3·SelfTeaching

    Weights are stage-dependent:
    - Stage 1 (warm-up): only InfoNCE (λ2=λ3=0)
    - Stage 2 (refinement): all three with tuned weights

    Default weights follow ablation findings in the referenced papers.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        mp_weight: float = 0.3,
        st_weight: float = 0.2,
    ):
        super().__init__()
        self.infonce       = InBatchInfoNCELoss(temperature)
        self.multi_pos     = MultiPositiveInfoNCELoss(temperature)
        self.self_teach    = SelfTeachingKLLoss(temperature)
        self.mp_weight     = mp_weight
        self.st_weight     = st_weight

    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_emb: Optional[torch.Tensor],
        positive_mask: Optional[torch.Tensor] = None,
        clean_emb: Optional[torch.Tensor] = None,
        noisy_emb: Optional[torch.Tensor] = None,
        doc_emb: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        losses = {}

        # 1. Base InfoNCE (always on)
        base = self.infonce(query_emb, positive_emb, negative_emb)
        losses["infonce"] = base.item()
        total = base

        # 2. Multi-positive (refinement stage)
        if positive_mask is not None:
            mp = self.multi_pos(query_emb, positive_emb, positive_mask)
            losses["multi_positive"] = mp.item()
            total = total + self.mp_weight * mp

        # 3. Self-teaching KL (refinement stage)
        if clean_emb is not None and noisy_emb is not None and doc_emb is not None:
            st = self.self_teach(clean_emb, noisy_emb, doc_emb)
            losses["self_teach"] = st.item()
            total = total + self.st_weight * st

        losses["total"] = total.item()
        return total, losses
