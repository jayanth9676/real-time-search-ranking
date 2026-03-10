"""Fast retrain to create new model checkpoint compatible with new architecture."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

import time
from training.config import TrainingConfig
from training.sota_trainer import SOTATrainer

print("Fast retraining for new architecture checkpoint...", flush=True)
t0 = time.time()

# Fast config: 2 epochs, minimal augmentation, smaller batch
config = TrainingConfig(
    num_epochs=2,
    augmentation_multiplier=1,
    batch_size=64,
    warmup_epochs=1,
    num_negatives=4,
    use_self_teaching=True,
    use_multi_positive=True,
    temperature=0.05,
    learning_rate=2e-3,
)
print(f"Config created. Epochs={config.num_epochs}, Aug={config.augmentation_multiplier}", flush=True)

trainer = SOTATrainer(config)
print(f"Trainer created. Params: {trainer.model.get_num_params():,}", flush=True)

history = trainer.train()
print(f"\nTotal time: {time.time()-t0:.1f}s", flush=True)
print(f"Final loss: {history['train_loss'][-1]:.4f}", flush=True)
print(f"Stages: {history['stage']}", flush=True)

# Now run evaluation
print("\n--- RUNNING EVALUATION ---", flush=True)
from inference.indexer import create_index
from inference.ranker import load_ranker
from utils.metrics import evaluate_ranker
import json

model_path = os.path.join(config.output_dir, 'best_sota_model.pt')
print(f"Model path: {model_path}", flush=True)
print(f"Model size: {os.path.getsize(model_path) / (1024*1024):.2f} MB", flush=True)

# Build index
with open('data.json', 'r') as f:
    data = json.load(f)
entities = list(set(item['target_entity'] for item in data))
print(f"Indexing {len(entities)} entities...", flush=True)

create_index(
    model_path=model_path,
    documents=entities,
    document_ids=entities,
    output_dir=config.output_dir
)

# Evaluate
ranker = load_ranker(
    model_path=model_path,
    index_path=os.path.join(config.output_dir, 'index.npy'),
    entities_path=os.path.join(config.output_dir, 'entities.json'),
    use_quantization=True
)

# Use test_data.json if available
eval_path = 'test_data.json' if os.path.exists('test_data.json') else 'data.json'
print(f"Evaluating on: {eval_path}", flush=True)
with open(eval_path, 'r') as f:
    test_data = json.load(f)

metrics = evaluate_ranker(ranker, test_data, k=5)
print("\nEvaluation Results:", flush=True)
for metric, value in metrics.items():
    print(f"  {metric}: {value:.4f}", flush=True)

# Benchmark
bench = ranker.benchmark(
    test_queries=[item['query'] for item in test_data[:20]],
    num_runs=50
)
print("\nBenchmark:", flush=True)
for metric, value in bench.items():
    print(f"  {metric}: {value:.2f}", flush=True)

# Memory
mem = ranker.get_memory_usage()
print("\nMemory:", flush=True)
for metric, value in mem.items():
    print(f"  {metric}: {value:.2f} MB", flush=True)

print("\nRETRAIN AND EVALUATE COMPLETED!", flush=True)
