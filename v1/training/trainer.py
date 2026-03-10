import os
import json
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Any, Optional
from pathlib import Path

from data.processor import CharacterTrigramProcessor
from data.augment import load_and_augment
from data.dataset import create_dataloader
from models.encoder import create_model
from models.losses import create_loss
from training.config import TrainingConfig


class Trainer:
    """
    Trainer for the Hybrid Trigram Bi-Encoder.
    
    Handles:
    - Data loading and augmentation
    - Training loop
    - Checkpointing
    - Metrics logging
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cpu')
        
        self.processor = CharacterTrigramProcessor(
            vocab_size=config.trigram_vocab_size,
            max_length=config.max_char_length
        )
        
        self.model = create_model(
            trigram_vocab_size=config.trigram_vocab_size,
            char_vocab_size=self.processor.get_char_vocab_size(),
            output_dim=config.output_dim
        ).to(self.device)
        
        self.loss_fn = create_loss(
            temperature=config.temperature,
            loss_type='multi_positive'
        )
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs,
            eta_min=config.learning_rate * 0.01
        )
        
        self.history = {
            'train_loss': [],
            'epoch_time': [],
            'learning_rate': []
        }
        
    def load_data(self):
        """Load and augment training data."""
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
        """Train for one epoch."""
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
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        epoch_time = time.time() - start_time
        avg_loss = total_loss / num_batches
        
        return avg_loss, epoch_time
    
    def train(self, num_epochs: Optional[int] = None) -> Dict[str, Any]:
        """Full training loop."""
        num_samples = self.load_data()
        num_epochs = num_epochs or self.config.num_epochs
        
        print(f"\n{'='*50}")
        print(f"Training Configuration:")
        print(f"  Model parameters: {self.model.get_num_params():,}")
        print(f"  Training samples: {num_samples}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {num_epochs}")
        print(f"{'='*50}\n")
        
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            
            train_loss, epoch_time = self.train_epoch(epoch)
            
            self.scheduler.step()
            
            self.history['train_loss'].append(train_loss)
            self.history['epoch_time'].append(epoch_time)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Epoch Time: {epoch_time:.2f}s")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            if train_loss < best_loss:
                best_loss = train_loss
                self.save_checkpoint('best_model.pt')
                print(f"  [*] Saved best model (loss: {best_loss:.4f})")
            
            print()
        
        return self.history
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'history': self.history
        }
        
        path = os.path.join(self.config.output_dir, filename)
        torch.save(checkpoint, path)
        print(f"  Model saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint.get('history', self.history)
        
        print(f"Model loaded from {path}")


def train_model(config: TrainingConfig = None) -> Trainer:
    """Factory function to create and train model."""
    if config is None:
        config = TrainingConfig()
    
    trainer = Trainer(config)
    history = trainer.train()
    
    return trainer, history
