import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Learning (SupCon) Loss.
    
    Based on "Supervised Contrastive Learning" (Khosla et al., 2020)
    
    Pulls together all items with the same label while pushing apart different labels.
    Better at preserving intra-class variance than InfoNCE.
    """
    
    def __init__(self, temperature: float = 0.07, margin: float = 0.0):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, embedding_dim)
            labels: (batch_size,) - class labels
        """
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        batch_size = embeddings.size(0)
        
        similarity_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature
        
        mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float()
        
        mask_diag = torch.eye(batch_size, device=embeddings.device)
        mask = mask - mask_diag
        
        pos_mask = mask
        neg_mask = 1.0 - mask
        
        pos_sim = (similarity_matrix * pos_mask).sum(dim=1)
        pos_count = pos_mask.sum(dim=1)
        
        pos_sim = pos_sim / (pos_count + 1e-8)
        
        exp_sim = torch.exp(similarity_matrix)
        
        exp_sim = exp_sim * (1 - mask_diag)
        
        neg_sim = (exp_sim * neg_mask).sum(dim=1)
        neg_count = neg_mask.sum(dim=1)
        neg_sim = neg_sim / (neg_count + 1e-8)
        
        loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + neg_sim + 1e-8))
        
        return loss.mean()


class TripletLossWithHardMining(nn.Module):
    """
    Triplet Loss with semi-hard negative mining.
    
    Based on "FaceNet: A Unified Embedding for Face Recognition and Clustering"
    
    Selects negatives that are further than the positive but within margin.
    """
    
    def __init__(self, margin: float = 1.0, mining: str = 'semi_hard'):
        super().__init__()
        self.margin = margin
        self.mining = mining
        
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            anchor: (batch_size, dim)
            positive: (batch_size, dim)
            negatives: (batch_size, num_neg, dim)
        """
        anchor = F.normalize(anchor, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)
        negatives = F.normalize(negatives, p=2, dim=2)
        
        pos_dist = 1 - torch.sum(anchor * positive, dim=1)
        
        batch_size = anchor.size(0)
        num_neg = negatives.size(1)
        
        anchor_expanded = anchor.unsqueeze(1).expand(-1, num_neg, -1)
        neg_dists = 1 - torch.sum(anchor_expanded * negatives, dim=2)
        
        if self.mining == 'semi_hard':
            mask = (neg_dists > pos_dist.unsqueeze(1)) & (neg_dists < pos_dist.unsqueeze(1) + self.margin)
        elif self.mining == 'hard':
            mask = neg_dists > pos_dist.unsqueeze(1)
        else:  # all
            mask = torch.ones_like(neg_dists, dtype=torch.bool)
        
        if mask.sum() > 0:
            hard_neg_dists = neg_dists.masked_fill(~mask, float('inf'))
            hard_neg_dists = hard_neg_dists.min(dim=1)[0]
            
            loss = F.relu(pos_dist - hard_neg_dists + self.margin)
            return loss.mean()
        else:
            return torch.tensor(0.0, device=anchor.device)


class SelfTeachingLoss(nn.Module):
    """
    Self-Teaching Loss for typo robustness.
    
    Based on "CharacterBERT and Self-Teaching for Improving the Robustness 
    of Dense Retrievers on Queries with Typos"
    
    Forces the model to give similar scores to clean and typo versions.
    """
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        
    def forward(
        self,
        clean_emb: torch.Tensor,
        typo_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            clean_emb: (batch_size, dim)
            typo_emb: (batch_size, dim) - same content with typos
        """
        clean_emb = F.normalize(clean_emb, p=2, dim=1)
        typo_emb = F.normalize(typo_emb, p=2, dim=1)
        
        similarity = torch.sum(clean_emb * typo_emb, dim=1) / self.temperature
        
        loss = -torch.log(torch.sigmoid(similarity))
        
        return loss.mean()


class AdvancedCombinedLoss(nn.Module):
    """
    Advanced Combined Loss: SupCon + Triplet + Self-Teaching.
    
    Combines multiple loss functions for better retrieval:
    1. SupCon: Best for intra-class variance
    2. Triplet: Hard negative focus
    3. Self-Teaching: Typo robustness
    """
    
    def __init__(
        self,
        supcon_temp: float = 0.07,
        triplet_margin: float = 1.0,
        self_teach_temp: float = 0.1,
        supcon_weight: float = 0.4,
        triplet_weight: float = 0.4,
        self_teach_weight: float = 0.2
    ):
        super().__init__()
        self.supcon = SupervisedContrastiveLoss(temperature=supcon_temp)
        self.triplet = TripletLossWithHardMining(margin=triplet_margin)
        self.self_teach = SelfTeachingLoss(temperature=self_teach_temp)
        
        self.supcon_weight = supcon_weight
        self.triplet_weight = triplet_weight
        self.self_teach_weight = self_teach_weight
        
    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_embs: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        typo_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        loss = torch.tensor(0.0, device=query_emb.device)
        
        if self.supcon_weight > 0 and labels is not None:
            combined_emb = torch.cat([query_emb, positive_emb], dim=0)
            combined_labels = torch.cat([labels, labels], dim=0)
            supcon_loss = self.supcon(combined_emb, combined_labels)
            loss = loss + self.supcon_weight * supcon_loss
            
        if self.triplet_weight > 0:
            triplet_loss = self.triplet(query_emb, positive_emb, negative_embs)
            loss = loss + self.triplet_weight * triplet_loss
            
        if self.self_teach_weight > 0 and typo_emb is not None:
            self_teach_loss = self.self_teach(query_emb, typo_emb)
            loss = loss + self.self_teach_weight * self_teach_loss
            
        return loss


class InfoNCELossWithHardNegatives(nn.Module):
    """
    InfoNCE with additional hard negatives from outside the batch.
    
    Combines in-batch negatives with external hard negatives.
    """
    
    def __init__(self, temperature: float = 0.1, hard_neg_weight: float = 0.3):
        super().__init__()
        self.temperature = temperature
        self.hard_neg_weight = hard_neg_weight
        
    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        in_batch_neg_embs: torch.Tensor,
        hard_neg_embs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        query_emb = F.normalize(query_emb, p=2, dim=1)
        pos_emb = F.normalize(positive_emb, p=2, dim=1)
        in_batch_neg_embs = F.normalize(in_batch_neg_embs, p=2, dim=2)
        
        pos_similarity = torch.sum(query_emb * pos_emb, dim=1) / self.temperature
        
        batch_size = query_emb.size(0)
        num_in_batch_neg = in_batch_neg_embs.size(1)
        
        query_expanded = query_emb.unsqueeze(1).expand(-1, num_in_batch_neg, -1)
        in_batch_neg_sim = torch.sum(query_expanded * in_batch_neg_embs, dim=2) / self.temperature
        
        in_batch_logits = torch.cat([pos_similarity.unsqueeze(1), in_batch_neg_sim], dim=1)
        in_batch_labels = torch.zeros(batch_size, dtype=torch.long, device=query_emb.device)
        
        in_batch_loss = F.cross_entropy(in_batch_logits, in_batch_labels)
        
        if hard_neg_embs is not None and self.hard_neg_weight > 0:
            hard_neg_embs = F.normalize(hard_neg_embs, p=2, dim=2)
            num_hard_neg = hard_neg_embs.size(1)
            
            query_expanded_hard = query_emb.unsqueeze(1).expand(-1, num_hard_neg, -1)
            hard_neg_sim = torch.sum(query_expanded_hard * hard_neg_embs, dim=2) / self.temperature
            
            all_neg_sim = torch.cat([in_batch_neg_sim, hard_neg_sim], dim=1)
            all_logits = torch.cat([pos_similarity.unsqueeze(1), all_neg_sim], dim=1)
            
            all_loss = F.cross_entropy(all_logits, in_batch_labels)
            
            loss = (1 - self.hard_neg_weight) * in_batch_loss + self.hard_neg_weight * all_loss
        else:
            loss = in_batch_loss
            
        return loss


def create_advanced_loss(
    loss_type: str = 'advanced',
    temperature: float = 0.1,
    margin: float = 1.0,
    **kwargs
) -> nn.Module:
    """Factory function to create advanced loss functions."""
    
    losses = {
        'supcon': SupervisedContrastiveLoss(temperature=temperature),
        'triplet': TripletLossWithHardMining(margin=margin),
        'self_teach': SelfTeachingLoss(temperature=temperature),
        'advanced': AdvancedCombinedLoss(
            supcon_temp=kwargs.get('supcon_temp', 0.07),
            triplet_margin=margin,
            self_teach_temp=kwargs.get('self_teach_temp', 0.1),
            supcon_weight=kwargs.get('supcon_weight', 0.4),
            triplet_weight=kwargs.get('triplet_weight', 0.4),
            self_teach_weight=kwargs.get('self_teach_weight', 0.2)
        ),
        'info_nce_hard': InfoNCELossWithHardNegatives(
            temperature=temperature,
            hard_neg_weight=kwargs.get('hard_neg_weight', 0.3)
        ),
    }
    
    return losses.get(loss_type, losses['advanced'])
