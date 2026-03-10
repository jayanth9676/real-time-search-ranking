#!/usr/bin/env python3
"""
Real-Time Hyperlocal Search Ranking System

A production-grade system for food delivery search ranking that:
- Handles typos and Hinglish queries
- Trains on laptop CPU
- Provides sub-20ms inference
- Fits in <20MB

Based on Hybrid Trigram Bi-Encoder architecture.
"""

import os
import sys
import json
import argparse
from pathlib import Path

from training.config import TrainingConfig
from training.trainer import Trainer
from training.big_trainer import BigModelTrainer
from training.sota_trainer import SOTATrainer
from inference.indexer import create_index
from inference.ranker import load_ranker, Ranker
from utils.metrics import evaluate_ranker
from training.improved_trainer import ImprovedSOTATrainer


def train(config: TrainingConfig = None, use_big: bool = False, use_sota: bool = False, use_improved: bool = False, loss_type: str = 'advanced'):
    """Train the model."""
    print("\n" + "="*60)
    if use_improved:
        print("TRAINING: Improved SOTA Bi-Encoder with ArcFace Loss")
    elif use_sota:
        print("TRAINING: SOTA Bi-Encoder (Target: 3-5M params, >99% Recall@5)")
    elif use_big:
        print("TRAINING: BIG Bi-Encoder V2")
    else:
        print("TRAINING: Hybrid Trigram Bi-Encoder")
    print("="*60 + "\n")
    
    if config is None:
        config = TrainingConfig()
    
    if use_improved:
        trainer = ImprovedSOTATrainer(config, loss_type=loss_type)
    elif use_sota:
        trainer = SOTATrainer(config)
    elif use_big:
        trainer = BigModelTrainer(config)
    else:
        trainer = Trainer(config)
    
    history = trainer.train()
    
    print("\nTraining complete!")
    print(f"Model saved to: {config.output_dir}")
    
    return trainer, history


def build_index(model_path: str = "output/best_model.pt", output_dir: str = "output"):
    """Build the document index."""
    print("\n" + "="*60)
    print("BUILDING INDEX")
    print("="*60 + "\n")
    
    with open('data.json', 'r') as f:
        data = json.load(f)
    
    entities = list(set(item['target_entity'] for item in data))
    print(f"Indexing {len(entities)} entities...")
    
    metadata = create_index(
        model_path=model_path,
        documents=entities,
        document_ids=entities,
        output_dir=output_dir
    )
    
    print(f"\nIndex built successfully!")
    print(f"  Documents: {metadata['num_documents']}")
    print(f"  Embedding dim: {metadata['embedding_dim']}")
    
    return metadata


def evaluate(model_path: str = "output/best_model.pt", 
             index_path: str = "output/index.npy",
             entities_path: str = "output/entities.json",
             data_path: str = None):
    """Evaluate the model."""
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60 + "\n")
    
    ranker = load_ranker(
        model_path=model_path,
        index_path=index_path,
        entities_path=entities_path,
        use_quantization=True
    )
    
    # Use test_data.json (held-out) if available, otherwise fall back to data.json
    if data_path is None:
        if os.path.exists('test_data.json'):
            data_path = 'test_data.json'
            print("Using held-out test set: test_data.json")
        else:
            data_path = 'data.json'
            print("Warning: No test_data.json found, evaluating on training data")
    
    with open(data_path, 'r') as f:
        test_data = json.load(f)
    
    metrics = evaluate_ranker(ranker, test_data, k=5)
    
    # Per-category breakdown
    categories = set(item.get('category', 'unknown') for item in test_data)
    if len(categories) > 1:
        print("\nPer-Category Breakdown:")
        for cat in sorted(categories):
            cat_data = [item for item in test_data if item.get('category', 'unknown') == cat]
            if cat_data:
                cat_metrics = evaluate_ranker(ranker, cat_data, k=5)
                print(f"  {cat}: R@1={cat_metrics.get('recall@1', 0):.3f} | "
                      f"R@5={cat_metrics.get('recall@5', 0):.3f} | "
                      f"MRR={cat_metrics.get('mrr', 0):.3f}")
    
    print("\nEvaluation Results:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    benchmark_results = ranker.benchmark(
        test_queries=[item['query'] for item in test_data[:20]],
        num_runs=50
    )
    
    print("\nBenchmark Results:")
    for metric, value in benchmark_results.items():
        print(f"  {metric}: {value:.2f}")
    
    memory_usage = ranker.get_memory_usage()
    print("\nMemory Usage:")
    for metric, value in memory_usage.items():
        print(f"  {metric}: {value:.2f} MB")
    
    return metrics, benchmark_results


def demo(model_path: str = "output/best_model.pt",
         index_path: str = "output/index.npy",
         entities_path: str = "output/entities.json"):
    """Run demo queries."""
    print("\n" + "="*60)
    print("DEMO: Real-Time Search Ranking")
    print("="*60 + "\n")
    
    try:
        ranker = load_ranker(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path,
            use_quantization=True
        )
    except FileNotFoundError:
        print("Model not found. Running with random embeddings for demo...")
        from inference.ranker import create_sample_ranker
        ranker = create_sample_ranker()
    
    test_queries = [
        "chiken biryni",
        "paneer butter masala",
        "kuch meetha ho jaye",
        "healthy salad lunch",
        "bhook lagi hai kuch teekha",
    ]
    
    print("\nSearch Results:")
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = ranker.search(query, top_k=3)
        for r in results:
            print(f"  {r.rank}. {r.entity} (score: {r.score:.3f})")


def run_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("RUNNING TESTS")
    print("="*60 + "\n")
    
    from tests.test_all import run_all_tests
    success = run_all_tests()
    return success


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Real-Time Hyperlocal Search Ranking System"
    )
    
    parser.add_argument(
        'command',
        choices=['train', 'index', 'evaluate', 'demo', 'all', 'train-big', 'train-sota', 'train-improve', 'test'],
        help='Command to run'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Output directory'
    )
    
    parser.add_argument(
        '--big',
        action='store_true',
        help='Use bigger model (more parameters, higher capacity)'
    )
    
    parser.add_argument(
        '--improved',
        action='store_true',
        help='Use improved SOTA model with ArcFace loss'
    )
    
    parser.add_argument(
        '--loss-type',
        type=str,
        default='advanced',
        choices=['arcface', 'hard_negative', 'circle', 'supcon', 'advanced'],
        help='Loss function type'
    )
    
    args = parser.parse_args()
    
    if args.command == 'test':
        run_tests()
        return
    
    use_sota = args.command == 'train-sota'
    use_improved = args.command == 'train-improve' or args.improved
    use_big = args.command == 'train-big' or args.big
    
    output_dir = args.output_dir
    
    if os.path.exists(os.path.join(output_dir, 'best_improved_model.pt')):
        use_improved = True
    elif os.path.exists(os.path.join(output_dir, 'best_sota_model.pt')):
        use_sota = True
    elif os.path.exists(os.path.join(output_dir, 'best_big_model.pt')):
        use_big = True
    
    if use_improved:
        model_file = 'best_improved_model.pt'
    elif use_sota:
        model_file = 'best_sota_model.pt'
    elif use_big:
        model_file = 'best_big_model.pt'
    else:
        model_file = 'best_model.pt'
    
    if args.command in ['train', 'train-big', 'train-sota', 'train-improve']:
        config = TrainingConfig()
        config.output_dir = args.output_dir
        loss_type = args.loss_type if use_improved else ('sota' if use_sota else 'multi_positive')
        trainer, history = train(config, use_big=use_big, use_sota=use_sota, use_improved=use_improved, loss_type=loss_type)
        
    elif args.command == 'index':
        model_path = os.path.join(args.output_dir, model_file)
        build_index(model_path=model_path, output_dir=args.output_dir)
        
    elif args.command == 'evaluate':
        model_path = os.path.join(args.output_dir, model_file)
        index_path = os.path.join(args.output_dir, 'index.npy')
        entities_path = os.path.join(args.output_dir, 'entities.json')
        evaluate(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path
        )
        
    elif args.command == 'demo':
        model_path = os.path.join(args.output_dir, model_file)
        index_path = os.path.join(args.output_dir, 'index.npy')
        entities_path = os.path.join(args.output_dir, 'entities.json')
        demo(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path
        )
        
    elif args.command == 'all':
        print("\n" + "="*60)
        print("FULL PIPELINE: Train -> Index -> Evaluate -> Demo")
        print("="*60 + "\n")
        
        config = TrainingConfig()
        config.output_dir = args.output_dir
        
        trainer, history = train(config)
        
        model_path = os.path.join(args.output_dir, 'best_model.pt')
        build_index(model_path=model_path, output_dir=args.output_dir)
        
        index_path = os.path.join(args.output_dir, 'index.npy')
        entities_path = os.path.join(args.output_dir, 'entities.json')
        evaluate(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path
        )
        
        demo(
            model_path=model_path,
            index_path=index_path,
            entities_path=entities_path
        )


if __name__ == "__main__":
    main()
