"""
SOTA Loss Functions for Search Ranking.

Research-backed implementations:
- True In-Batch InfoNCE with full N-1 negatives [Karpukhin et al., 2020]
- Multi-Positive Contrastive Learning [arxiv:2403.10939, Sidiropoulos & Kanoulas, 2024]
- Self-Teaching KL Distillation [arxiv:2204.00716, Zhuang & Zuccon, 2022]
- Combined loss with tunable weights per [arxiv:2104.08051, STAR]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InBatchInfoNCELoss(nn.Module):
    """
    True In-Batch InfoNCE Loss.
    
    Uses ALL other items in the batch as negatives, giving N-1 negatives
    per anchor for batch_size=N. This is the standard formulation from
    DPR [Karpukhin et al., 2020] and is critical for good contrastive learning.
    
    The original implementation only used 4 explicit negatives, leaving
    most of the batch's information unused.
    """
    
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            query_embeddings: (batch_size, dim)
            positive_embeddings: (batch_size, dim) 
            negative_embeddings: (batch_size, num_neg, dim) optional explicit negatives
        """
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        
        # In-batch similarity: each query against ALL positives in batch
        # Shape: (batch_size, batch_size)
        in_batch_sim = torch.matmul(query_emb, pos_emb.T) / self.temperature
        
        # If explicit negatives provided, include them too
        if negative_embeddings is not None:
            neg_emb = F.normalize(negative_embeddings, p=2, dim=2)
            batch_size = query_emb.size(0)
            num_neg = neg_emb.size(1)
            
            # Shape: (batch_size, num_neg)
            query_expanded = query_emb.unsqueeze(1).expand(-1, num_neg, -1)
            neg_sim = torch.sum(query_expanded * neg_emb, dim=2) / self.temperature
            
            # Concat: (batch_size, batch_size + num_neg)
            logits = torch.cat([in_batch_sim, neg_sim], dim=1)
        else:
            logits = in_batch_sim
        
        # Labels: diagonal (each query's positive is at index i)
        labels = torch.arange(query_emb.size(0), device=query_emb.device)
        
        return F.cross_entropy(logits, labels)


class MultiPositiveInfoNCELoss(nn.Module):
    """
    Multi-Positive InfoNCE Loss per [arxiv:2403.10939].
    
    Extends InfoNCE to handle multiple positives per anchor by averaging
    log-softmax over all positive items. This gives denser gradients and
    better handles the case where multiple augmented queries map to the
    same entity.
    
    L_MCE(x, X+, X-) = -(1/|X+|) Σ_{x+ ∈ X+} log[exp(f(x,x+)/τ) / 
                        (exp(f(x,x+)/τ) + Σ_{x- ∈ X-} exp(f(x,x-)/τ))]
    """
    
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor = None,
        positive_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            query_embeddings: (batch_size, dim)
            positive_embeddings: (batch_size, dim) 
            negative_embeddings: (batch_size, num_neg, dim)
            positive_mask: (batch_size, batch_size) binary mask where 1 means
                          items share the same entity (multi-positive grouping)
        """
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        batch_size = query_emb.size(0)
        
        # Full similarity matrix: (batch_size, batch_size)
        sim_matrix = torch.matmul(query_emb, pos_emb.T) / self.temperature
        
        # Add explicit negatives if provided
        if negative_embeddings is not None:
            neg_emb = F.normalize(negative_embeddings, p=2, dim=2)
            num_neg = neg_emb.size(1)
            query_expanded = query_emb.unsqueeze(1).expand(-1, num_neg, -1)
            neg_sim = torch.sum(query_expanded * neg_emb, dim=2) / self.temperature
            full_logits = torch.cat([sim_matrix, neg_sim], dim=1)
        else:
            full_logits = sim_matrix
        
        # Build positive mask
        if positive_mask is None:
            # Default: only diagonal is positive
            positive_mask = torch.eye(batch_size, dtype=torch.bool, device=query_emb.device)
        else:
            positive_mask = positive_mask.bool()
        
        # Extend mask if we have explicit negatives (they're all negative)
        if negative_embeddings is not None:
            neg_mask = torch.zeros(batch_size, neg_emb.size(1), 
                                   dtype=torch.bool, device=query_emb.device)
            full_pos_mask = torch.cat([positive_mask, neg_mask], dim=1)
        else:
            full_pos_mask = positive_mask
        
        # Multi-positive loss: average log-softmax over all positives
        log_softmax = full_logits - torch.logsumexp(full_logits, dim=1, keepdim=True)
        
        # Mask to select only positive positions
        pos_log_probs = log_softmax * full_pos_mask.float()
        
        # Average over positives per query, then over batch
        num_positives = full_pos_mask.float().sum(dim=1).clamp(min=1)
        loss = -(pos_log_probs.sum(dim=1) / num_positives).mean()
        
        return loss


class SelfTeachingKLLoss(nn.Module):
    """
    Self-Teaching KL Divergence Loss per [arxiv:2204.00716].
    
    Minimizes the KL divergence between the score distribution of the
    clean (typo-free) query and its noisy (typo/Hinglish) variants.
    This forces the model to produce consistent rankings regardless of
    input noise.
    
    L_KL = KL(σ(s_clean/τ) || σ(s_noisy/τ))
    """
    
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        
    def forward(
        self,
        clean_query_emb: torch.Tensor,
        noisy_query_emb: torch.Tensor,
        candidate_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            clean_query_emb: (batch_size, dim) embeddings from clean queries
            noisy_query_emb: (batch_size, dim) embeddings from typo/Hinglish queries
            candidate_emb: (num_candidates, dim) candidate embeddings to score against
        """
        clean_emb = F.normalize(clean_query_emb, p=2, dim=1)
        noisy_emb = F.normalize(noisy_query_emb, p=2, dim=1)
        cand_emb = F.normalize(candidate_emb, p=2, dim=1)
        
        # Score distributions
        clean_scores = torch.matmul(clean_emb, cand_emb.T) / self.temperature
        noisy_scores = torch.matmul(noisy_emb, cand_emb.T) / self.temperature
        
        # Teacher distribution (from clean queries) - detached to prevent gradient flow
        teacher_dist = F.softmax(clean_scores.detach(), dim=1)
        
        # Student distribution (from noisy queries)
        student_log_dist = F.log_softmax(noisy_scores, dim=1)
        
        # KL divergence: KL(teacher || student)
        kl_loss = F.kl_div(student_log_dist, teacher_dist, reduction='batchmean')
        
        return kl_loss


class SOTALoss(nn.Module):
    """
    Combined SOTA Loss for search ranking training.
    
    L = w₁·L_retrieval + w₂·L_multi_positive + w₃·L_self_teach
    
    Based on findings from:
    - [arxiv:2403.10939] Multi-positive contrastive learning for typo robustness
    - [arxiv:2204.00716] CharacterBERT self-teaching
    - [arxiv:2104.08051] STAR: mixing hard negatives with random (α≈0.1)
    """
    
    def __init__(
        self,
        temperature: float = 0.05,
        retrieval_weight: float = 1.0,
        multi_positive_weight: float = 0.3,
        self_teach_weight: float = 0.2
    ):
        super().__init__()
        self.retrieval_loss = InBatchInfoNCELoss(temperature=temperature)
        self.multi_positive_loss = MultiPositiveInfoNCELoss(temperature=temperature)
        self.self_teach_loss = SelfTeachingKLLoss(temperature=temperature)
        
        self.retrieval_weight = retrieval_weight
        self.multi_positive_weight = multi_positive_weight
        self.self_teach_weight = self_teach_weight
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor = None,
        positive_mask: torch.Tensor = None,
        clean_query_emb: torch.Tensor = None,
        noisy_query_emb: torch.Tensor = None
    ) -> dict:
        """
        Returns dict with total loss and components for logging.
        """
        # Primary retrieval loss with in-batch negatives
        l_retrieval = self.retrieval_loss(
            query_embeddings, positive_embeddings, negative_embeddings
        )
        
        total_loss = self.retrieval_weight * l_retrieval
        loss_dict = {'retrieval_loss': l_retrieval.item()}
        
        # Multi-positive loss (when positive_mask is available)
        if positive_mask is not None and positive_mask.sum() > positive_mask.size(0):
            l_mp = self.multi_positive_loss(
                query_embeddings, positive_embeddings, 
                negative_embeddings, positive_mask
            )
            total_loss = total_loss + self.multi_positive_weight * l_mp
            loss_dict['multi_positive_loss'] = l_mp.item()
        
        # Self-teaching KL loss (when clean/noisy pairs available)
        if clean_query_emb is not None and noisy_query_emb is not None:
            # Use positive embeddings as candidates for KL alignment
            l_st = self.self_teach_loss(
                clean_query_emb, noisy_query_emb, positive_embeddings
            )
            total_loss = total_loss + self.self_teach_weight * l_st
            loss_dict['self_teach_loss'] = l_st.item()
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict


# Legacy support
class ContrastiveLoss(nn.Module):
    """Standard contrastive loss with in-batch negatives (legacy)."""
    
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, query_embeddings, positive_embeddings):
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        sim = torch.matmul(query_emb, pos_emb.T) / self.temperature
        labels = torch.arange(query_emb.size(0), device=query_emb.device)
        return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2


def create_loss(temperature: float = 0.05, loss_type: str = 'sota') -> nn.Module:
    """Factory function to create loss function."""
    if loss_type == 'sota':
        return SOTALoss(temperature=temperature)
    elif loss_type == 'inbatch':
        return InBatchInfoNCELoss(temperature=temperature)
    elif loss_type == 'multi_positive':
        return MultiPositiveInfoNCELoss(temperature=temperature)
    elif loss_type == 'contrastive':
        return ContrastiveLoss(temperature=temperature)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
