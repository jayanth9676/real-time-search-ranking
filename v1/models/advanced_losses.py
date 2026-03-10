import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ArcFaceRetrievalLoss(nn.Module):
    """
    ArcFace-style loss for retrieval with angular margin.
    Adapted from face recognition to query-document matching.
    
    Key improvements over InfoNCE:
    - Adds angular margin to positive similarity
    - Creates sharper decision boundary
    - Better for hard negative discrimination
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        margin: float = 0.35,
        scale: float = 30.0
    ):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.scale = scale
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            query_embeddings: (batch_size, embedding_dim)
            positive_embeddings: (batch_size, embedding_dim)
            negative_embeddings: (batch_size, num_negatives, embedding_dim)
        """
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        
        cos_theta = torch.sum(query_emb * pos_emb, dim=1)
        
        cos_theta_m = cos_theta * math.cos(self.margin) - \
                     torch.sqrt(1 - torch.pow(cos_theta, 2) + 1e-8) * math.sin(self.margin)
        
        cos_theta_m = torch.clamp(cos_theta_m, -1, 1)
        
        logits_pos = cos_theta_m * self.scale / self.temperature
        
        if negative_embeddings is not None:
            neg_emb = F.normalize(negative_embeddings, p=2, dim=2)
            
            batch_size = query_emb.size(0)
            num_negatives = neg_emb.size(1)
            
            query_expanded = query_emb.unsqueeze(1).expand(-1, num_negatives, -1)
            
            logits_neg = torch.sum(query_expanded * neg_emb, dim=2) * self.scale / self.temperature
            
            logits = torch.cat([logits_pos.unsqueeze(1), logits_neg], dim=1)
            
            labels = torch.zeros(batch_size, dtype=torch.long, device=query_embeddings.device)
            
            loss = F.cross_entropy(logits, labels)
        else:
            pos_exp = torch.exp(logits_pos)
            loss = -torch.log(pos_exp / (pos_exp + 1))
            
        return loss.mean()


class HardNegativeMiningLoss(nn.Module):
    """
    Combined loss with hard negative mining.
    Uses InfoNCE + ranking loss on hardest negatives.
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        margin: float = 0.2,
        hard_neg_weight: float = 0.3
    ):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.hard_neg_weight = hard_neg_weight
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor
    ) -> torch.Tensor:
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        neg_emb = F.normalize(negative_embeddings, p=2, dim=2)
        
        batch_size = query_emb.size(0)
        num_negatives = neg_emb.size(1)
        
        pos_sim = torch.sum(query_emb * pos_emb, dim=1) / self.temperature
        
        query_expanded = query_emb.unsqueeze(1).expand(-1, num_negatives, -1)
        neg_sim = torch.sum(query_expanded * neg_emb, dim=2) / self.temperature
        
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=query_embeddings.device)
        
        info_nce_loss = F.cross_entropy(logits, labels)
        
        hardest_neg_sim = neg_sim.max(dim=1)[0]
        ranking_loss = F.relu(hardest_neg_sim - pos_sim + self.margin).mean()
        
        loss = info_nce_loss + self.hard_neg_weight * ranking_loss
        
        return loss


class CircleLoss(nn.Module):
    """
    Circle Loss - unified perspective for similarity optimization.
    Allows different weighting for positives and negatives.
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        gamma: float = 80.0,
        margin: float = 0.25
    ):
        super().__init__()
        self.temperature = temperature
        self.gamma = gamma
        self.margin = margin
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor
    ) -> torch.Tensor:
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        neg_emb = F.normalize(negative_embeddings, p=2, dim=2)
        
        pos_sim = torch.sum(query_emb * pos_emb, dim=1)
        
        query_expanded = query_emb.unsqueeze(1).expand_as(neg_emb)
        neg_sim = torch.sum(query_expanded * neg_emb, dim=2)
        
        alpha_p = F.relu(pos_sim - 1.0 + self.margin)
        alpha_n = F.relu(neg_sim + self.margin)
        
        loss_pos = -alpha_p * pos_sim
        loss_neg = alpha_n * neg_sim.mean(dim=1)
        
        loss = self.gamma * (loss_pos + loss_neg).mean()
        
        return loss


class SupervisedContrastiveRetrievalLoss(nn.Module):
    """
    Supervised Contrastive Loss for retrieval.
    Uses multiple positives from same query.
    """
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor
    ) -> torch.Tensor:
        batch_size = query_embeddings.size(0)
        
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        
        all_emb = torch.cat([query_emb, pos_emb], dim=0)
        
        sim_matrix = torch.matmul(all_emb, all_emb.T) / self.temperature
        
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=query_embeddings.device)
        sim_matrix = sim_matrix.masked_fill(mask, -1e9)
        
        labels = torch.arange(batch_size, device=query_embeddings.device)
        
        loss_q2d = F.cross_entropy(sim_matrix[:batch_size, batch_size:], labels)
        loss_d2q = F.cross_entropy(sim_matrix[batch_size:, :batch_size], labels)
        
        return (loss_q2d + loss_d2q) / 2


class AdvancedRetrievalLoss(nn.Module):
    """
    Combined loss combining multiple strategies:
    - ArcFace margin for positive discrimination
    - Hard negative ranking for negative separation
    - Circle Loss for flexible optimization
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        arcface_margin: float = 0.3,
        scale: float = 32.0,
        ranking_weight: float = 0.2
    ):
        super().__init__()
        self.temperature = temperature
        self.arcface_margin = arcface_margin
        self.scale = scale
        self.ranking_weight = ranking_weight
        
    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor
    ) -> torch.Tensor:
        query_emb = F.normalize(query_embeddings, p=2, dim=1)
        pos_emb = F.normalize(positive_embeddings, p=2, dim=1)
        neg_emb = F.normalize(negative_embeddings, p=2, dim=2)
        
        batch_size = query_emb.size(0)
        num_negatives = neg_emb.size(1)
        
        cos_theta = torch.sum(query_emb * pos_emb, dim=1)
        
        cos_theta_m = cos_theta * math.cos(self.arcface_margin) - \
                     torch.sqrt(1 - torch.pow(cos_theta, 2) + 1e-8) * math.sin(self.arcface_margin)
        cos_theta_m = torch.clamp(cos_theta_m, -1, 1)
        
        logits_pos = cos_theta_m * self.scale / self.temperature
        
        query_expanded = query_emb.unsqueeze(1).expand(-1, num_negatives, -1)
        logits_neg = torch.sum(query_expanded * neg_emb, dim=2) * self.scale / self.temperature
        
        logits = torch.cat([logits_pos.unsqueeze(1), logits_neg], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=query_embeddings.device)
        
        arcface_loss = F.cross_entropy(logits, labels)
        
        hardest_neg = logits_neg.max(dim=1)[0]
        ranking_loss = F.relu(hardest_neg - cos_theta_m * self.scale / self.temperature + 0.5).mean()
        
        return arcface_loss + self.ranking_weight * ranking_loss


def create_advanced_loss(
    loss_type: str = 'advanced',
    temperature: float = 0.07,
    **kwargs
) -> nn.Module:
    """Factory function to create advanced loss functions."""
    
    if loss_type == 'arcface':
        return ArcFaceRetrievalLoss(
            temperature=temperature,
            margin=kwargs.get('margin', 0.35),
            scale=kwargs.get('scale', 30.0)
        )
    elif loss_type == 'hard_negative':
        return HardNegativeMiningLoss(
            temperature=temperature,
            margin=kwargs.get('margin', 0.2),
            hard_neg_weight=kwargs.get('hard_neg_weight', 0.3)
        )
    elif loss_type == 'circle':
        return CircleLoss(
            temperature=temperature,
            gamma=kwargs.get('gamma', 80.0),
            margin=kwargs.get('margin', 0.25)
        )
    elif loss_type == 'supcon':
        return SupervisedContrastiveRetrievalLoss(
            temperature=temperature
        )
    elif loss_type == 'advanced':
        return AdvancedRetrievalLoss(
            temperature=temperature,
            arcface_margin=kwargs.get('arcface_margin', 0.3),
            scale=kwargs.get('scale', 32.0),
            ranking_weight=kwargs.get('ranking_weight', 0.2)
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
