import os
import sys
import json
import time
import random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.processor import CharacterTrigramProcessor
from data.augment import load_and_augment
from data.dataset import create_dataloader
from models.sota_encoder import create_sota_model
from models.encoder import create_model
from inference.indexer import Indexer
from inference.ranker import Ranker, load_ranker
from utils.metrics import evaluate_ranker


def test_processor():
    """Test the character trigram processor."""
    print("\n" + "="*50)
    print("Testing Character Trigram Processor")
    print("="*50)
    
    processor = CharacterTrigramProcessor(vocab_size=20000, max_length=50)
    
    test_texts = [
        "chicken biryani",
        "paneer butter masala",
        "pizza",
        "test123"
    ]
    
    for text in test_texts:
        trigram_ids = processor.text_to_trigrams(text)
        char_ids = processor.text_to_char_ids(text)
        print(f"  '{text}' -> trigrams: {len(trigram_ids)}, chars: {len(char_ids)}")
    
    print(f"  Char vocab size: {processor.get_char_vocab_size()}")
    print("  [PASS] Processor test")
    return True


def test_augmentation():
    """Test data augmentation."""
    print("\n" + "="*50)
    print("Testing Data Augmentation")
    print("="*50)
    
    from data.augment import DataAugmenter
    
    augmenter = DataAugmenter()
    
    test_samples = [
        {"query": "chicken biryani", "target_entity": "Biryani", "category": "main"},
        {"query": "paneer butter masala", "target_entity": "Paneer", "category": "veg"}
    ]
    
    for sample in test_samples:
        augmented = augmenter.augment_sample(sample, multiplier=2)
        print(f"  Original: '{sample['query']}'")
        for aug in augmented[1:]:
            print(f"    Augmented: '{aug['query']}'")
    
    print("  [PASS] Augmentation test")
    return True


def test_model_creation():
    """Test model creation."""
    print("\n" + "="*50)
    print("Testing Model Creation")
    print("="*50)
    
    processor = CharacterTrigramProcessor(vocab_size=20000, max_length=50)
    
    # Test SOTA model
    sota_model = create_sota_model(
        trigram_vocab_size=20000,
        char_vocab_size=processor.get_char_vocab_size(),
        output_dim=128
    )
    sota_params = sota_model.get_num_params()
    print(f"  SOTA Model parameters: {sota_params:,}")
    
    # Test small model
    small_model = create_model(
        trigram_vocab_size=20000,
        char_vocab_size=processor.get_char_vocab_size(),
        output_dim=128
    )
    small_params = small_model.get_num_params()
    print(f"  Small Model parameters: {small_params:,}")
    
    print("  [PASS] Model creation test")
    return True


def test_forward_pass():
    """Test forward pass through models."""
    print("\n" + "="*50)
    print("Testing Forward Pass")
    print("="*50)
    
    processor = CharacterTrigramProcessor(vocab_size=20000, max_length=50)
    
    # Create SOTA model
    model = create_sota_model(
        trigram_vocab_size=20000,
        char_vocab_size=processor.get_char_vocab_size(),
        output_dim=128
    )
    model.eval()
    
    # Test data
    batch = {
        'query_trigram_ids': torch.randint(0, 20000, (4, 30)),
        'query_char_ids': torch.randint(0, 64, (4, 50)),
        'positive_trigram_ids': torch.randint(0, 20000, (4, 30)),
        'positive_char_ids': torch.randint(0, 64, (4, 50)),
        'negative_trigram_ids': torch.randint(0, 20000, (4, 3, 30)),
        'negative_char_ids': torch.randint(0, 64, (4, 3, 50)),
    }
    
    with torch.no_grad():
        start = time.time()
        outputs = model(batch)
        elapsed = time.time() - start
        
    print(f"  Forward pass time: {elapsed*1000:.2f}ms")
    print(f"  Query embedding shape: {outputs['query_embeddings'].shape}")
    print(f"  Positive embedding shape: {outputs['positive_embeddings'].shape}")
    print(f"  Negative embedding shape: {outputs['negative_embeddings'].shape}")
    
    print("  [PASS] Forward pass test")
    return True


def test_data_loading():
    """Test data loading and dataloader."""
    print("\n" + "="*50)
    print("Testing Data Loading")
    print("="*50)
    
    if not os.path.exists('data.json'):
        print("  [SKIP] data.json not found")
        return False
    
    processor = CharacterTrigramProcessor(vocab_size=20000, max_length=50)
    
    # Load and augment data
    augmented_data = load_and_augment('data.json', multiplier=2)
    print(f"  Augmented data size: {len(augmented_data)}")
    
    # Create dataloader
    dataloader = create_dataloader(
        data=augmented_data,
        processor=processor,
        batch_size=8,
        shuffle=True,
        num_negatives=4
    )
    
    print(f"  Number of batches: {len(dataloader)}")
    
    # Get one batch
    for batch in dataloader:
        print(f"  Batch keys: {list(batch.keys())}")
        print(f"  Query trigram shape: {batch['query_trigram_ids'].shape}")
        break
    
    print("  [PASS] Data loading test")
    return True


def test_training_step():
    """Test a single training step."""
    print("\n" + "="*50)
    print("Testing Training Step")
    print("="*50)
    
    if not os.path.exists('data.json'):
        print("  [SKIP] data.json not found")
        return False
    
    processor = CharacterTrigramProcessor(vocab_size=20000, max_length=50)
    
    # Create model
    model = create_sota_model(
        trigram_vocab_size=20000,
        char_vocab_size=processor.get_char_vocab_size(),
        output_dim=128
    )
    
    # Create loss
    from models.losses import create_loss
    loss_fn = create_loss(temperature=0.1, loss_type='multi_positive')
    
    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # Load data
    augmented_data = load_and_augment('data.json', multiplier=1)
    dataloader = create_dataloader(
        data=augmented_data,
        processor=processor,
        batch_size=8,
        shuffle=True,
        num_negatives=4
    )
    
    # Training step
    model.train()
    for batch in dataloader:
        optimizer.zero_grad()
        outputs = model(batch)
        loss = loss_fn(
            outputs['query_embeddings'],
            outputs['positive_embeddings'],
            outputs['negative_embeddings']
        )
        loss.backward()
        optimizer.step()
        print(f"  Loss: {loss.item():.4f}")
        break
    
    print("  [PASS] Training step test")
    return True


def test_inference():
    """Test inference with pre-trained model."""
    print("\n" + "="*50)
    print("Testing Inference")
    print("="*50)
    
    model_path = 'output/best_sota_model.pt'
    index_path = 'output/index.npy'
    entities_path = 'output/entities.json'
    
    if not os.path.exists(model_path):
        print(f"  [SKIP] Model not found: {model_path}")
        return False
    
    if not os.path.exists(index_path):
        print(f"  [SKIP] Index not found: {index_path}")
        return False
    
    try:
        ranker = load_ranker(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path,
            use_quantization=False
        )
        
        # Test queries
        test_queries = [
            "chicken biryani",
            "paneer butter masala",
            "pizza",
            "salad"
        ]
        
        for query in test_queries:
            results = ranker.search(query, top_k=3)
            print(f"  Query: '{query}'")
            for r in results:
                print(f"    {r.rank}. {r.entity} (score: {r.score:.3f})")
        
        # Benchmark
        latencies = []
        for _ in range(20):
            start = time.time()
            ranker.score_query(test_queries[_ % len(test_queries)])
            latencies.append((time.time() - start) * 1000)
        
        print(f"  Average latency: {np.mean(latencies):.2f}ms")
        
        print("  [PASS] Inference test")
        return True
    except Exception as e:
        print(f"  [FAIL] Inference error: {e}")
        return False


def test_full_evaluation():
    """Test full evaluation with metrics."""
    print("\n" + "="*50)
    print("Testing Full Evaluation")
    print("="*50)
    
    model_path = 'output/best_sota_model.pt'
    index_path = 'output/index.npy'
    entities_path = 'output/entities.json'
    
    if not os.path.exists('data.json'):
        print("  [SKIP] data.json not found")
        return False
    
    if not os.path.exists(model_path):
        print(f"  [SKIP] Model not found: {model_path}")
        return False
    
    try:
        ranker = load_ranker(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path,
            use_quantization=True
        )
        
        with open('data.json', 'r') as f:
            test_data = json.load(f)
        
        metrics = evaluate_ranker(ranker, test_data, k=5)
        
        print("  Evaluation Metrics:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.4f}")
        
        print("  [PASS] Full evaluation test")
        return True
    except Exception as e:
        print(f"  [FAIL] Evaluation error: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("RUNNING ALL TESTS")
    print("="*60)
    
    # Set UTF-8 encoding for Windows
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    tests = [
        ("Processor", test_processor),
        ("Augmentation", test_augmentation),
        ("Model Creation", test_model_creation),
        ("Forward Pass", test_forward_pass),
        ("Data Loading", test_data_loading),
        ("Training Step", test_training_step),
        ("Inference", test_inference),
        ("Full Evaluation", test_full_evaluation),
    ]
    
    results = []
    
    for name, test_fn in tests:
        try:
            passed = test_fn()
            results.append((name, "PASS" if passed else "FAIL"))
        except Exception as e:
            print(f"  [ERROR] {e}")
            results.append((name, f"ERROR: {e}"))
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for name, result in results:
        status = "PASS" if result == "PASS" else "FAIL"
        print(f"  [{status}] {name}: {result}")
    
    passed = sum(1 for _, r in results if r == "PASS")
    total = len(results)
    print(f"\n  Total: {passed}/{total} passed")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
