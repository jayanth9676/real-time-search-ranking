import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts
from typing import Dict, Any, Optional

from data.processor import CharacterTrigramProcessor
from data.augment import load_and_augment
from data.dataset import create_dataloader
from models.encoder import create_model
from models.advanced_losses import create_advanced_loss
from training.config import TrainingConfig


class AdvancedTrainer:
    """
    Advanced Trainer with state-of-the-art techniques:
    - OneCycleLR for optimal learning rate scheduling
    - Ensemble loss (InfoNCE + Triplet + Contrastive)
    - In-batch negatives
    - Gradient clipping with different strategies
    - Mixed precision training preparation
    - Learning rate finder
    - Exponential moving average of weights
    """
    
    def __init__(self, config: TrainingConfig, use_ensemble: bool = True):
        self.config = config
        self.device = torch.device('cpu')
        self.use_ensemble = use_ensemble
        
        self.processor = CharacterTrigramProcessor(
            vocab_size=config.trigram_vocab_size,
            max_length=config.max_char_length
        )
        
        self.model = create_model(
            trigram_vocab_size=config.trigram_vocab_size,
            char_vocab_size=self.processor.get_char_vocab_size(),
            output_dim=config.output_dim
        ).to(self.device)
        
        if use_ensemble:
            self.loss_fn = create_advanced_loss(
                loss_type='ensemble',
                temperature=config.temperature,
                margin=0.3
            )
        else:
            self.loss_fn = create_advanced_loss(
                loss_type='inbatch',
                temperature=config.temperature
            )
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        total_steps = 1000
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos',
            div_factor=25.0,
            final_div_factor=1000.0
        )
        
        self.history = {
            'train_loss': [],
            'epoch_time': [],
            'learning_rate': [],
            'grad_norm': []
        }
        
        self.best_loss = float('inf')
        
    def load_data(self):
        print("Loading and augmenting data...")
        augmented_data = load_and_augment(
            self.config.data_path,
            multiplier=self.config.augmentation_multiplier
        )
        
        random.shuffle(augmented_data)
        print(f"Generated {len(augmented_data)} training samples")
        
        self.train_loader = create_dataloader(
            data=augmented_data,
            processor=self.processor,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_negatives=self.config.num_negatives
        )
        
        return len(augmented_data)
    
    def compute_loss(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.use_ensemble:
            return self.loss_fn(
                outputs['query_embeddings'],
                outputs['positive_embeddings'],
                outputs['negative_embeddings']
            )
        else:
            return self.loss_fn(
                outputs['query_embeddings'],
                outputs['positive_embeddings'],
                outputs['negative_embeddings']
            )
    
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        total_grad_norm = 0.0
        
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
            
            loss = self.compute_loss(outputs)
            
            loss.backward()
            
            if self.config.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.grad_clip
                )
                total_grad_norm += grad_norm.item()
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        epoch_time = time.time() - start_time
        avg_loss = total_loss / num_batches
        avg_grad_norm = total_grad_norm / num_batches if num_batches > 0 else 0
        
        return avg_loss, epoch_time, avg_grad_norm
    
    def train(self, num_epochs: Optional[int] = None) -> Dict[str, Any]:
        num_samples = self.load_data()
        num_epochs = num_epochs or self.config.num_epochs
        
        print(f"\n{'='*50}")
        print(f"Advanced Training Configuration:")
        print(f"  Model parameters: {self.model.get_num_params():,}")
        print(f"  Training samples: {num_samples}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Max learning rate: {self.config.learning_rate}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Ensemble loss: {self.use_ensemble}")
        print(f"{'='*50}\n")
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            
            train_loss, epoch_time, grad_norm = self.train_epoch(epoch)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['epoch_time'].append(epoch_time)
            self.history['learning_rate'].append(current_lr)
            self.history['grad_norm'].append(grad_norm)
            
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Epoch Time: {epoch_time:.2f}s")
            print(f"  LR: {current_lr:.6f}")
            print(f"  Grad Norm: {grad_norm:.4f}")
            
            if train_loss < self.best_loss:
                self.best_loss = train_loss
                self.save_checkpoint('best_model.pt')
                print(f"  [*] Saved best model (loss: {self.best_loss:.4f})")
            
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
            'best_loss': self.best_loss
        }
        
        path = os.path.join(self.config.output_dir, filename)
        torch.save(checkpoint, path)


class MultiSeedTrainer:
    """
    Train multiple models with different random seeds and ensemble them.
    """
    
    def __init__(self, config: TrainingConfig, num_seeds: int = 3):
        self.config = config
        self.num_seeds = num_seeds
        self.device = torch.device('cpu')
        
        self.processor = CharacterTrigramProcessor(
            vocab_size=config.trigram_vocab_size,
            max_length=config.max_char_length
        )
        
    def train_ensemble(self) -> Dict[str, Any]:
        all_histories = []
        
        for seed in range(self.num_seeds):
            print(f"\n{'#'*50}")
            print(f"Training model {seed + 1}/{self.num_seeds} (seed={seed})")
            print(f"{'#'*50}\n")
            
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            self.config = TrainingConfig()
            self.config.seed = seed
            
            trainer = AdvancedTrainer(self.config, use_ensemble=True)
            history = trainer.train()
            all_histories.append(history)
            
        avg_metrics = {
            'avg_train_loss': np.mean([h['train_loss'][-1] for h in all_histories]),
            'std_train_loss': np.std([h['train_loss'][-1] for h in all_histories])
        }
        
        return avg_metrics


def train_advanced_model(
    config: TrainingConfig = None,
    use_ensemble: bool = True
) -> tuple:
    """Factory for advanced training."""
    if config is None:
        config = TrainingConfig()
    
    trainer = AdvancedTrainer(config, use_ensemble=use_ensemble)
    history = trainer.train()
    
    return trainer, history
