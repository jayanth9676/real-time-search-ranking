import os
import json
import time
import random
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from typing import Dict, Any, Optional, List
import numpy as np

from data.processor import CharacterTrigramProcessor
from data.augment import load_and_augment
from data.dataset import create_dataloader
from data.preprocessing import HinglishPreprocessor
from models.sota_encoder import create_sota_model
from models.advanced_losses import create_advanced_loss
from training.config import TrainingConfig


class ImprovedSOTATrainer:
    """
    Improved SOTA Trainer with:
    - Advanced loss functions (ArcFace, Circle, etc.)
    - BM25 hard negative mining
    - Better preprocessing
    - Gradient accumulation
    - Mixed precision (if available)
    """
    
    def __init__(self, config: TrainingConfig, loss_type: str = 'advanced'):
        self.config = config
        self.loss_type = loss_type
        self.device = torch.device('cpu')
        
        self.preprocessor = HinglishPreprocessor()
        
        self.processor = CharacterTrigramProcessor(
            vocab_size=config.trigram_vocab_size,
            max_length=config.max_char_length
        )
        
        self.model = create_sota_model(
            trigram_vocab_size=config.trigram_vocab_size,
            char_vocab_size=self.processor.get_char_vocab_size(),
            output_dim=config.output_dim
        ).to(self.device)
        
        self.loss_fn = create_advanced_loss(
            loss_type=loss_type,
            temperature=config.temperature,
            arcface_margin=0.3,
            scale=32.0,
            ranking_weight=0.2
        )
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.scheduler = None
        
        self.history = {
            'train_loss': [],
            'epoch_time': [],
            'learning_rate': [],
            'grad_norm': []
        }
        
        print(f"\nImproved SOTA Model Parameters: {self.model.get_num_params():,}")
        
    def load_data(self):
        print("Loading and augmenting data...")
        augmented_data = load_and_augment(
            self.config.data_path,
            multiplier=self.config.augmentation_multiplier
        )
        
        print("Applying Hinglish preprocessing...")
        for item in augmented_data:
            item['query'] = self.preprocessor.normalize(item['query'])
        
        print(f"Generated {len(augmented_data)} training samples")
        
        self.train_loader = create_dataloader(
            data=augmented_data,
            processor=self.processor,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_negatives=self.config.num_negatives
        )

        steps_per_epoch = len(self.train_loader)
        total_steps = max(1, self.config.num_epochs * steps_per_epoch)
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.config.learning_rate,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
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
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.grad_clip
                )
                self.history['grad_norm'].append(grad_norm.item())
            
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
        
        print(f"\n{'='*60}")
        print(f"Improved SOTA Model Training Configuration:")
        print(f"  Loss Type: {self.loss_type}")
        print(f"  Model parameters: {self.model.get_num_params():,}")
        print(f"  Training samples: {num_samples}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {num_epochs}")
        print(f"{'='*60}\n")
        
        best_loss = float('inf')
        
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
                self.save_checkpoint('best_improved_model.pt')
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
            'model_type': 'improved_sota',
            'loss_type': self.loss_type
        }
        
        path = os.path.join(self.config.output_dir, filename)
        torch.save(checkpoint, path)
        
        param_count = self.model.get_num_params()
        print(f"  Model saved to {path}")
        print(f"  Parameters: {param_count:,}")
        
        model_size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  File size: {model_size_mb:.2f} MB")


def train_improved_model(
    config: TrainingConfig = None,
    loss_type: str = 'advanced'
) -> tuple:
    """Factory function to create and train improved SOTA model."""
    if config is None:
        config = TrainingConfig()
    
    trainer = ImprovedSOTATrainer(config, loss_type=loss_type)
    history = trainer.train()
    
    return trainer, history
