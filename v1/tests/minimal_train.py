"""Minimal end-to-end pipeline verification (1 epoch, tiny dataset)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Force unbuffered output
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

import time
from training.config import TrainingConfig
from training.sota_trainer import SOTATrainer

print("Starting minimal training...", flush=True)
t0 = time.time()

# 1 epoch, minimal augmentation, small batch
config = TrainingConfig(
    num_epochs=1,
    augmentation_multiplier=1,
    batch_size=32,
    warmup_epochs=0,
    num_negatives=3,
    use_self_teaching=False,
    use_multi_positive=False,
)
print(f"Config created in {time.time()-t0:.1f}s", flush=True)

trainer = SOTATrainer(config)
print(f"Trainer created in {time.time()-t0:.1f}s", flush=True)

history = trainer.train()
print(f"\nTotal time: {time.time()-t0:.1f}s", flush=True)
print(f"Final loss: {history['train_loss'][-1]:.4f}", flush=True)
print("Pipeline verification PASSED!", flush=True)
