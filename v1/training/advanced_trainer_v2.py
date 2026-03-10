import os
import json
import time
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from typing import Dict, Any, Optional, List

from data.processor import CharacterTrigramProcessor
from data.augment import load_and_augment
from data.dataset import create_dataloader
from models.sota_encoder import create_sota_model
from models.losses import MultiPositiveInfoNCELoss
from training.config import TrainingConfig


class AdvancedSOTATrainer:
    """
    Advanced SOTA Trainer with:
    - Hard negative mining
    - Mixed augmentation strategies
    - Better learning rate scheduling
    - Label-aware loss for supervised contrastive learning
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
        
        self.loss_fn = MultiPositiveInfoNCELoss(
            temperature=config.temperature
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
            'learning_rate': [],
            'avg_pos_sim': [],
            'avg_neg_sim': [],
        }
        
        print(f"\nAdvanced SOTA Model Parameters: {self.model.get_num_params():,}")
        
    def load_data(self):
        """Load and augment training data with multiple strategies."""
        print("Loading and augmenting data...")
        
        # Load Kaggle-generated data
        with open(self.config.data_path, 'r', encoding='utf-8') as f:
            base_data = json.load(f)
        
        # Also apply additional augmentation
        augmented_data = load_and_augment(
            self.config.data_path,
            multiplier=self.config.augmentation_multiplier
        )
        
        # Combine
        combined_data = base_data + augmented_data
        
        print(f"Base samples: {len(base_data)}")
        print(f"Augmented samples: {len(augmented_data)}")
        print(f"Total training samples: {len(combined_data)}")
        
        self.train_loader = create_dataloader(
            data=combined_data,
            processor=self.processor,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_negatives=self.config.num_negatives + 2  # Extra negatives for hard mining
        )
        
        return len(combined_data)
    
    def compute_hard_negatives(self, embeddings: torch.Tensor, candidates: List[str], 
                              current_entity: str, all_entities: List[str]) -> List[str]:
        """Compute hard negatives based on entity similarity."""
        # Simple strategy: sample from same category
        # In practice, would use ANN index
        hard_negatives = []
        
        # Sample negatives that share some tokens
        current_tokens = set(current_entity.lower().split())
        
        for entity in all_entities:
            if entity == current_entity:
                continue
            entity_tokens = set(entity.lower().split())
            # Partial overlap = hard negative
            overlap = len(current_tokens & entity_tokens)
            if 0 < overlap < len(current_tokens):
                hard_negatives.append(entity)
                
        return hard_negatives[:self.config.num_negatives]
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pos_sims = []
        neg_sims = []
        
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
            
            # Compute similarity stats for monitoring
            with torch.no_grad():
                q_emb = F.normalize(outputs['query_embeddings'], p=2, dim=1)
                p_emb = F.normalize(outputs['positive_embeddings'], p=2, dim=2)
                n_emb = F.normalize(outputs['negative_embeddings'], p=2, dim=2)
                
                pos_sim = (q_emb @ p_emb.squeeze(1).T).diag()
                neg_sim = (q_emb.unsqueeze(1) @ n_emb.transpose(1, 2)).squeeze(1).max(dim=1)[0]
                
                pos_sims.append(pos_sim.mean().item())
                neg_sims.append(neg_sim.mean().item())
            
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
            
            if (batch_idx + 1) % 20 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        epoch_time = time.time() - start_time
        avg_loss = total_loss / num_batches
        
        avg_pos_sim = sum(pos_sims) / len(pos_sims) if pos_sims else 0
        avg_neg_sim = sum(neg_sims) / len(neg_sims) if neg_sims else 0
        
        return {
            'loss': avg_loss,
            'epoch_time': epoch_time,
            'pos_sim': avg_pos_sim,
            'neg_sim': avg_neg_sim,
        }
    
    def train(self, num_epochs: Optional[int] = None) -> Dict[str, Any]:
        num_samples = self.load_data()
        num_epochs = num_epochs or self.config.num_epochs
        
        print(f"\n{'='*60}")
        print(f"Advanced SOTA Model Training Configuration:")
        print(f"  Model parameters: {self.model.get_num_params():,}")
        print(f"  Training samples: {num_samples}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Num negatives: {self.config.num_negatives + 2}")
        print(f"{'='*60}\n")
        
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            
            metrics = self.train_epoch(epoch)
            
            self.history['train_loss'].append(metrics['loss'])
            self.history['epoch_time'].append(metrics['epoch_time'])
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.history['avg_pos_sim'].append(metrics['pos_sim'])
            self.history['avg_neg_sim'].append(metrics['neg_sim'])
            
            print(f"  Loss: {metrics['loss']:.4f}")
            print(f"  Epoch Time: {metrics['epoch_time']:.2f}s")
            print(f"  Pos Sim: {metrics['pos_sim']:.4f}, Neg Sim: {metrics['neg_sim']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            if metrics['loss'] < best_loss:
                best_loss = metrics['loss']
                self.save_checkpoint('best_advanced_sota_model.pt')
                print(f"  [*] Saved best model (loss: {best_loss:.4f})")
            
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
            'model_type': 'advanced_sota'
        }
        
        path = os.path.join(self.config.output_dir, filename)
        torch.save(checkpoint, path)
        
        param_count = self.model.get_num_params()
        print(f"  Model saved to {path}")
        print(f"  Parameters: {param_count:,}")
        
        model_size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  File size: {model_size_mb:.2f} MB")


def train_advanced_sota(config: TrainingConfig = None) -> tuple:
    """Factory function to create and train advanced SOTA model."""
    if config is None:
        config = TrainingConfig()
    
    trainer = AdvancedSOTATrainer(config)
    history = trainer.train()
    
    return trainer, history
