"""Quick training to verify the full SOTA pipeline works end-to-end."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config import TrainingConfig
from training.sota_trainer import SOTATrainer

# Quick training (3 epochs, smaller augmentation) for verification
config = TrainingConfig(
    num_epochs=3,
    augmentation_multiplier=2,
    batch_size=64,
    warmup_epochs=1
)
trainer = SOTATrainer(config)
history = trainer.train()

print('\n--- TRAINING COMPLETED ---')
print(f'Final loss: {history["train_loss"][-1]:.4f}')
print(f'Stages: {history["stage"]}')
print(f'Epoch times: {[f"{t:.1f}s" for t in history["epoch_time"]]}')
