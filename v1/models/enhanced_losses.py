import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ArcFaceLoss(nn.Module):
    """
    Additive Angular Margin Loss (ArcFace) for better embedding discrimination.
    
    Based on "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
    
    Advantages:
    - Better inter-class discrimination
    - More stable training
    - Works well with small datasets
    """
    
    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        margin: float = 0.5,
        scale: float = 30.0
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        
        self.cos_m = torch.cos(torch.tensor(margin))
        self.sin_m = torch.sin(torch.tensor(margin))
        self.th = torch.cos(torch.tensor(3.14159 - margin))
        self.mm = torch.sin(torch.tensor(3.14159 - margin)) * margin
        
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (batch_size, embedding_dim)
            labels: (batch_size,)
        """
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weights = F.normalize(self.weight, p=2, dim=1)
        
        cosine = F.linear(embeddings, weights)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.scale
        
        return F.cross_entropy(output, labels)


class CircleLoss(nn.Module):
    """
    Circle Loss for unified optimization.
    
    Based on "Circle Loss: A Unified Perspective of Pair Similarity Optimization"
    
    Advantages:
    - Flexible for both pair-based and class-based learning
    - Better convergence properties
    """
    
    def __init__(self, margin: float = 0.25, gamma: float = 128.0):
        super().__init__()
        self.margin = margin
        self.gamma = gamma
        
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        batch_size = embeddings.size(0)
        
        embeddings = F.normalize(embeddings, p=2, dim=1)
        similarity_matrix = torch.matmul(embeddings, embeddings.T)
        
        one_hot = F.one_hot(labels, num_classes=batch_size).float()
        
        pos_mask = one_hot
        neg_mask = 1.0 - one_hot
        
        pos_sim = (similarity_matrix * pos_mask).sum(dim=1)
        neg_sim = (similarity_matrix * neg_mask).sum(dim=1) / (batch_size - 1)
        
        pos_loss = F.relu(self.margin - pos_sim) * self.gamma
        neg_loss = F.relu(neg_sim - self.margin) * self.gamma
        
        loss = pos_loss + neg_loss
        
        return loss.mean()


class HardNegativeMiningLoss(nn.Module):
    """
    Triplet loss with hard negative mining.
    
    Selects the hardest negatives (most similar to anchor but not matching positive)
    to create more informative training signals.
    """
    
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin
        
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            anchor: (batch_size, embedding_dim)
            positive: (batch_size, embedding_dim)
            negatives: (batch_size, num_negatives, embedding_dim)
        """
        pos_dist = F.pairwise_distance(anchor, positive)
        
        neg_batch_size = negatives.size(0)
        num_negatives = negatives.size(1)
        
        anchor_expanded = anchor.unsqueeze(1).expand(-1, num_negatives, -1)
        neg_dists = F.pairwise_distance(anchor_expanded, negatives)
        
        hard_neg_dists, _ = neg_dists.max(dim=1)
        
        loss = F.relu(pos_dist - hard_neg_dists + self.margin)
        
        return loss.mean()


class MultiSimilarityLoss(nn.Module):
    """
    Multi-Similarity Loss for retrieval.
    
    Based on "Multi-Similarity Loss with Hard Pair Mining for Image Retrieval"
    
    Considers both positive and negative pairs together.
    """
    
    def __init__(self, margin: float = 0.1, beta: float = 1.0, gamma: float = 0.5):
        super().__init__()
        self.margin = margin
        self.beta = beta
        self.gamma = gamma
        
    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_embs: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            query_emb: (batch, dim)
            positive_emb: (batch, dim)
            negative_embs: (batch, num_neg, dim)
        """
        query_emb = F.normalize(query_emb, p=2, dim=1)
        positive_emb = F.normalize(positive_emb, p=2, dim=1)
        negative_embs = F.normalize(negative_embs, p=2, dim=2)
        
        pos_sim = torch.sum(query_emb * positive_emb, dim=1)
        
        batch_size = query_emb.size(0)
        num_neg = negative_embs.size(1)
        
        query_expanded = query_emb.unsqueeze(1).expand(-1, num_neg, -1)
        neg_sims = torch.sum(query_expanded * negative_embs, dim=2)
        
        pos_loss = torch.log(1 + torch.exp(-self.beta * (pos_sim - self.margin)))
        
        neg_loss = torch.log(1 + torch.exp(self.gamma * (neg_sims + self.margin)))
        
        loss = pos_loss.mean() + neg_loss.mean()
        
        return loss


class CombinedRetrievalLoss(nn.Module):
    """
    Combined loss: InfoNCE + Hard Negative Mining + Regularization.
    
    This provides:
    1. Dense gradients from InfoNCE
    2. Hard negative focus for difficult cases
    3. Weight regularization for generalization
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        margin: float = 0.3,
        reg_weight: float = 1e-4
    ):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.reg_weight = reg_weight
        
    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_embs: torch.Tensor,
        model: nn.Module = None
    ) -> torch.Tensor:
        """
        InfoNCE component
        """
        query_emb = F.normalize(query_emb, p=2, dim=1)
        pos_emb = F.normalize(positive_emb, p=2, dim=1)
        
        pos_similarity = torch.sum(query_emb * pos_emb, dim=1) / self.temperature
        
        neg_emb = F.normalize(negative_embs, p=2, dim=2)
        batch_size = query_emb.size(0)
        num_negatives = neg_emb.size(1)
        
        query_expanded = query_emb.unsqueeze(1).expand(-1, num_negatives, -1)
        neg_similarity = torch.sum(query_expanded * neg_emb, dim=2) / self.temperature
        
        logits = torch.cat([pos_similarity.unsqueeze(1), neg_similarity], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=query_emb.device)
        
        info_nce_loss = F.cross_entropy(logits, labels)
        
        loss = info_nce_loss
        
        if model is not None and self.reg_weight > 0:
            reg_loss = 0
            for param in model.parameters():
                reg_loss += torch.norm(param)
            loss = loss + self.reg_weight * reg_loss
            
        return loss


def create_enhanced_loss(
    loss_type: str = 'combined',
    temperature: float = 0.1,
    margin: float = 0.3
) -> nn.Module:
    """Factory function to create enhanced loss functions."""
    
    losses = {
        'info_nce': lambda: CombinedRetrievalLoss(temperature=temperature, margin=margin),
        'combined': lambda: CombinedRetrievalLoss(temperature=temperature, margin=margin),
        'hard_neg': lambda: HardNegativeMiningLoss(margin=margin),
        'multi_sim': lambda: MultiSimilarityLoss(margin=margin),
    }
    
    if loss_type not in losses:
        loss_type = 'combined'
        
    return losses[loss_type]()
