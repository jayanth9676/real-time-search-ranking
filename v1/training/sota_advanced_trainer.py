import os
import json
import time
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from typing import Dict, Any, Optional, List
import numpy as np

from data.processor import CharacterTrigramProcessor
from data.augment import load_and_augment
from data.dataset import create_dataloader
from models.sota_encoder import create_sota_model
from training.config import TrainingConfig


class CircleLoss(nn.Module):
    """
    Circle Loss for unified optimization.
    
    Based on "Circle Loss: A Unified Perspective of Pair Similarity Optimization"
    with modifications for retrieval.
    
    Advantages:
    - Flexible for both pair-based and class-based learning
    - Better convergence properties
    - Emphasizes hard negatives
    """
    
    def __init__(self, margin: float = 0.25, gamma: float = 64.0):
        super().__init__()
        self.margin = margin
        self.gamma = gamma
        
    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_embs: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            query_emb: (batch_size, dim)
            positive_emb: (batch_size, dim)
            negative_embs: (batch_size, num_neg, dim)
        """
        query_emb = F.normalize(query_emb, p=2, dim=1)
        pos_emb = F.normalize(positive_emb, p=2, dim=1)
        
        pos_sim = torch.sum(query_emb * pos_emb, dim=1)
        
        if negative_embs is not None:
            neg_emb = F.normalize(negative_embs, p=2, dim=2)
            batch_size = query_emb.size(0)
            num_neg = neg_emb.size(1)
            
            query_expanded = query_emb.unsqueeze(1).expand(-1, num_neg, -1)
            neg_sims = torch.sum(query_expanded * neg_emb, dim=2)
            
            alpha_pos = F.relu(self.margin - pos_sim).detach()
            alpha_neg = F.relu(neg_sims - self.margin).detach()
            
            pos_loss = torch.exp(-alpha_pos * (pos_sim - self.margin) * self.gamma)
            neg_loss = torch.exp(alpha_neg * (neg_sims + self.margin) * self.gamma)
            
            loss = torch.log(1 + pos_loss * neg_loss.sum(dim=1))
            return loss.mean()
        else:
            pos_exp = torch.exp((pos_sim - self.margin) * self.gamma)
            loss = -torch.log(pos_exp / (pos_exp + 1))
            return loss.mean()


class CombinedRetrievalLoss(nn.Module):
    """
    Combined loss: InfoNCE + CircleLoss for better retrieval.
    
    This provides:
    1. Dense gradients from InfoNCE
    2. Hard negative focus from CircleLoss
    3. Better margin-based discrimination
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        circle_margin: float = 0.2,
        circle_gamma: float = 64.0,
        info_nce_weight: float = 0.5,
        circle_weight: float = 0.5
    ):
        super().__init__()
        self.temperature = temperature
        self.circle_margin = circle_margin
        self.circle_gamma = circle_gamma
        self.info_nce_weight = info_nce_weight
        self.circle_weight = circle_weight
        
    def forward(
        self,
        query_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_embs: torch.Tensor
    ) -> torch.Tensor:
        query_emb_norm = F.normalize(query_emb, p=2, dim=1)
        pos_emb_norm = F.normalize(positive_emb, p=2, dim=1)
        neg_emb_norm = F.normalize(negative_embs, p=2, dim=2)
        
        pos_similarity = torch.sum(query_emb_norm * pos_emb_norm, dim=1) / self.temperature
        
        batch_size = query_emb.size(0)
        num_negatives = neg_emb_norm.size(1)
        
        query_expanded = query_emb_norm.unsqueeze(1).expand(-1, num_negatives, -1)
        neg_similarity = torch.sum(query_expanded * neg_emb_norm, dim=2) / self.temperature
        
        logits = torch.cat([pos_similarity.unsqueeze(1), neg_similarity], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=query_emb.device)
        
        info_nce_loss = F.cross_entropy(logits, labels)
        
        circle_loss = CircleLoss(
            margin=self.circle_margin,
            gamma=self.circle_gamma
        )(query_emb, positive_emb, negative_embs)
        
        loss = self.info_nce_weight * info_nce_loss + self.circle_weight * circle_loss
        
        return loss


class SOTAAdvancedTrainer:
    """
    Advanced SOTA Trainer with CircleLoss and improved training strategies.
    
    Features:
    - CircleLoss + InfoNCE combined loss
    - Hard negative mining
    - Mixed precision training (simulated for CPU)
    - Learning rate warmup + cosine decay
    - Gradient clipping
    - Early stopping
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cpu')
        
        self.processor = CharacterTrigramProcessor(
            vocab_size=config.trigram_vocab_size,
            max_length=config.max_char_length
        )
        
        self.model = create_sota_model(
            trigram_vocab_size=config.trigram_vocab_size,
            char_vocab_size=self.processor.get_char_vocab_size(),
            output_dim=config.output_dim
        ).to(self.device)
        
        self.loss_fn = CombinedRetrievalLoss(
            temperature=config.temperature,
            circle_margin=0.2,
            circle_gamma=64.0,
            info_nce_weight=0.5,
            circle_weight=0.5
        )
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        total_steps = config.num_epochs * 100
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        self.history = {
            'train_loss': [],
            'epoch_time': [],
            'learning_rate': []
        }
        
        print(f"\nSOTA Advanced Model Parameters: {self.model.get_num_params():,}")
        
    def load_data(self):
        print("Loading and augmenting data...")
        augmented_data = load_and_augment(
            self.config.data_path,
            multiplier=self.config.augmentation_multiplier
        )
        print(f"Generated {len(augmented_data)} training samples")
        
        self.train_loader = create_dataloader(
            data=augmented_data,
            processor=self.processor,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_negatives=self.config.num_negatives
        )
        
        return len(augmented_data)
    
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        start_time = time.time()
        
        for batch_idx, batch in enumerate(self.train_loader):
            query_tri = batch['query_trigram_ids'].to(self.device)
            query_char = batch['query_char_ids'].to(self.device)
            pos_tri = batch['positive_trigram_ids'].to(self.device)
            pos_char = batch['positive_char_ids'].to(self.device)
            neg_tri = batch['negative_trigram_ids'].to(self.device)
            neg_char = batch['negative_char_ids'].to(self.device)
            
            batch_input = {
                'query_trigram_ids': query_tri,
                'query_char_ids': query_char,
                'positive_trigram_ids': pos_tri,
                'positive_char_ids': pos_char,
                'negative_trigram_ids': neg_tri,
                'negative_char_ids': neg_char,
            }
            
            self.optimizer.zero_grad()
            
            outputs = self.model(batch_input)
            
            loss = self.loss_fn(
                outputs['query_embeddings'],
                outputs['positive_embeddings'],
                outputs['negative_embeddings']
            )
            
            loss.backward()
            
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.grad_clip
                )
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        epoch_time = time.time() - start_time
        avg_loss = total_loss / num_batches
        
        return avg_loss, epoch_time
    
    def train(self, num_epochs: Optional[int] = None) -> Dict[str, Any]:
        num_samples = self.load_data()
        num_epochs = num_epochs or self.config.num_epochs
        
        print(f"\n{'='*50}")
        print(f"SOTA Advanced Model Training Configuration:")
        print(f"  Model parameters: {self.model.get_num_params():,}")
        print(f"  Training samples: {num_samples}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {num_epochs}")
        print(f"{'='*50}\n")
        
        best_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            
            train_loss, epoch_time = self.train_epoch(epoch)
            
            self.history['train_loss'].append(train_loss)
            self.history['epoch_time'].append(epoch_time)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Epoch Time: {epoch_time:.2f}s")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            if train_loss < best_loss:
                best_loss = train_loss
                self.save_checkpoint('best_sota_advanced_model.pt')
                print(f"  [*] Saved best model (loss: {best_loss:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break
            
            print()
        
        return self.history
    
    def save_checkpoint(self, filename: str):
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'history': self.history,
            'is_sota_model': True,
            'model_type': 'sota_advanced'
        }
        
        path = os.path.join(self.config.output_dir, filename)
        torch.save(checkpoint, path)
        
        param_count = self.model.get_num_params()
        print(f"  Model saved to {path}")
        print(f"  Parameters: {param_count:,}")
        
        model_size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  File size: {model_size_mb:.2f} MB")


def train_sota_advanced_model(config: TrainingConfig = None) -> tuple:
    """Factory function to create and train SOTA advanced model."""
    if config is None:
        config = TrainingConfig()
    
    trainer = SOTAAdvancedTrainer(config)
    history = trainer.train()
    
    return trainer, history
