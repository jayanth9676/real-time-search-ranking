"""
Real-World Test on Kaggle-Style Data
=====================================

Tests the trained v9.0 model on realistic food delivery data
similar to Zomato/Swiggy datasets from Kaggle.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import json
import time
import numpy as np
from model_v9_ultimate import UltimateSearchRankerV9
from typing import List, Tuple, Dict

def load_real_data():
    """Load real-world menu items."""
    with open('data/real_world_data.json', 'r') as f:
        data = json.load(f)
    return data['menu_items']

def compute_metrics(results: List[Tuple[str, float]], expected: str, k: int = 5):
    """Compute ranking metrics."""
    # Find rank of expected item
    rank = None
    for i, (item, score) in enumerate(results, 1):
        if expected.lower() in item.lower() or item.lower() in expected.lower():
            rank = i
            break
    
    if rank is None:
        return {
            'recall@1': 0, 'recall@5': 0, 'recall@10': 0,
            'mrr': 0, 'ndcg@5': 0, 'rank': None
        }
    
    return {
        'recall@1': 1 if rank == 1 else 0,
        'recall@5': 1 if rank <= 5 else 0,
        'recall@10': 1 if rank <= 10 else 0,
        'mrr': 1.0 / rank,
        'ndcg@5': 1.0 / np.log2(rank + 1) if rank <= 5 else 0,
        'rank': rank
    }

def test_real_world():
    """Test on real-world queries."""
    print("=" * 80)
    print("REAL-WORLD TEST - KAGGLE-STYLE DATA")
    print("=" * 80)
    
    # Load model
    print("\n📦 Loading trained model...")
    model = UltimateSearchRankerV9()
    
    # Try real-data model first, fallback to original
    try:
        model.load_state_dict(torch.load("models/model_v9_real_data.pt"))
        print("✅ Loaded real-data trained model")
    except:
        model.load_state_dict(torch.load("models/model_v9_best.pt"))
        print("✅ Loaded original trained model")
    
    model.eval()
    
    # Load real data
    menu_items = load_real_data()
    print(f"\n📊 Dataset: {len(menu_items)} real menu items")
    
    # Real-world test queries (diverse, realistic)
    test_cases = [
        # Task A: Restaurant-style queries
        ("biryani", "Hyderabadi Chicken Biryani", "restaurant"),
        ("chicken curry", "Butter Chicken", "restaurant"),
        ("south indian food", "Masala Dosa", "restaurant"),
        ("chinese food", "Hakka Noodles", "restaurant"),
        ("paneer dishes", "Paneer Butter Masala", "restaurant"),
        
        # Task B: Dish-specific queries
        ("spicy chicken", "Chicken 65", "dish"),
        ("butter paneer", "Paneer Butter Masala", "dish"),
        ("dosa", "Masala Dosa", "dish"),
        ("fried rice", "Fried Rice", "dish"),
        ("mutton curry", "Rogan Josh", "dish"),
        ("dal", "Dal Makhani", "dish"),
        ("fish curry", "Fish Curry", "dish"),
        
        # Task C: Typo queries
        ("chiken biryani", "Hyderabadi Chicken Biryani", "typo"),
        ("paner tikka", "Paneer Tikka", "typo"),
        ("buttr chicken", "Butter Chicken", "typo"),
        ("masla dosa", "Masala Dosa", "typo"),
        ("hakka noddles", "Hakka Noodles", "typo"),
        ("dal makhni", "Dal Makhani", "typo"),
        
        # Semantic queries
        ("spicy food", "Chicken 65", "semantic"),
        ("vegetarian curry", "Paneer Butter Masala", "semantic"),
        ("breakfast", "Idli Sambar", "semantic"),
        ("rice dish", "Hyderabadi Chicken Biryani", "semantic"),
    ]
    
    # Run tests
    results_by_task = {'restaurant': [], 'dish': [], 'typo': [], 'semantic': []}
    all_results = []
    
    print("\n" + "=" * 80)
    print("TESTING...")
    print("=" * 80)
    
    latencies = []
    
    for query, expected, task in test_cases:
        start = time.time()
        with torch.no_grad():
            results = model.forward(query, menu_items, top_k=10)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        
        metrics = compute_metrics(results, expected, k=5)
        metrics['query'] = query
        metrics['expected'] = expected
        metrics['task'] = task
        metrics['top_3'] = results[:3]
        
        results_by_task[task].append(metrics)
        all_results.append(metrics)
    
    # Print examples
    print("\n" + "=" * 80)
    print("EXAMPLE RESULTS")
    print("=" * 80)
    
    for task_name in ['restaurant', 'dish', 'typo', 'semantic']:
        task_results = results_by_task[task_name]
        if not task_results:
            continue
        
        print(f"\n{task_name.upper()} Queries:")
        for i, r in enumerate(task_results[:3], 1):
            status = "✅" if r['recall@5'] else "❌"
            print(f"\n{i}. Query: '{r['query']}'")
            print(f"   Expected: {r['expected']}")
            print(f"   Rank: {r['rank']} {status}")
            print(f"   Top 3:")
            for j, (item, score) in enumerate(r['top_3'], 1):
                marker = "✅" if r['expected'].lower() in item.lower() else "  "
                print(f"     {marker} {j}. {item} ({score:.4f})")
    
    # Aggregate metrics
    print("\n" + "=" * 80)
    print("AGGREGATE METRICS")
    print("=" * 80)
    
    for task_name, task_results in results_by_task.items():
        if not task_results:
            continue
        
        recall1 = np.mean([r['recall@1'] for r in task_results]) * 100
        recall5 = np.mean([r['recall@5'] for r in task_results]) * 100
        recall10 = np.mean([r['recall@10'] for r in task_results]) * 100
        mrr = np.mean([r['mrr'] for r in task_results])
        ndcg5 = np.mean([r['ndcg@5'] for r in task_results])
        
        print(f"\n{task_name.upper()} ({len(task_results)} queries):")
        print(f"  Recall@1:  {recall1:.1f}%")
        print(f"  Recall@5:  {recall5:.1f}%")
        print(f"  Recall@10: {recall10:.1f}%")
        print(f"  MRR:       {mrr:.4f}")
        print(f"  NDCG@5:    {ndcg5:.4f}")
    
    # Overall metrics
    print("\n" + "=" * 80)
    print("OVERALL PERFORMANCE")
    print("=" * 80)
    
    overall_recall1 = np.mean([r['recall@1'] for r in all_results]) * 100
    overall_recall5 = np.mean([r['recall@5'] for r in all_results]) * 100
    overall_recall10 = np.mean([r['recall@10'] for r in all_results]) * 100
    overall_mrr = np.mean([r['mrr'] for r in all_results])
    overall_ndcg5 = np.mean([r['ndcg@5'] for r in all_results])
    
    print(f"\nTotal Queries: {len(all_results)}")
    print(f"Dataset Size: {len(menu_items)} items")
    print(f"\nRecall@1:  {overall_recall1:.1f}%")
    print(f"Recall@5:  {overall_recall5:.1f}%")
    print(f"Recall@10: {overall_recall10:.1f}%")
    print(f"MRR:       {overall_mrr:.4f}")
    print(f"NDCG@5:    {overall_ndcg5:.4f}")
    
    # Latency
    print("\n" + "=" * 80)
    print("LATENCY ANALYSIS")
    print("=" * 80)
    
    print(f"\nFirst query (build index): {latencies[0]:.1f}ms")
    print(f"Subsequent queries (cached):")
    print(f"  Mean:   {np.mean(latencies[1:]):.1f}ms")
    print(f"  Median: {np.median(latencies[1:]):.1f}ms")
    print(f"  P95:    {np.percentile(latencies[1:], 95):.1f}ms")
    print(f"  P99:    {np.percentile(latencies[1:], 99):.1f}ms")
    
    # Pass/Fail
    print("\n" + "=" * 80)
    print("VERDICT")
    print("=" * 80)
    
    passed = overall_recall5 >= 90.0 and overall_mrr >= 0.85
    
    if passed:
        print(f"\n✅ TEST PASSED")
        print(f"   Recall@5: {overall_recall5:.1f}% >= 90%")
        print(f"   MRR: {overall_mrr:.4f} >= 0.85")
    else:
        print(f"\n⚠️ TEST NEEDS IMPROVEMENT")
        print(f"   Recall@5: {overall_recall5:.1f}% (target: 90%)")
        print(f"   MRR: {overall_mrr:.4f} (target: 0.85)")
    
    print("\n" + "=" * 80)
    
    return {
        'overall': {
            'recall@1': overall_recall1,
            'recall@5': overall_recall5,
            'recall@10': overall_recall10,
            'mrr': overall_mrr,
            'ndcg@5': overall_ndcg5
        },
        'by_task': {
            task: {
                'recall@5': np.mean([r['recall@5'] for r in results]) * 100,
                'mrr': np.mean([r['mrr'] for r in results])
            }
            for task, results in results_by_task.items() if results
        },
        'latency': {
            'mean': np.mean(latencies[1:]),
            'p95': np.percentile(latencies[1:], 95)
        }
    }

if __name__ == "__main__":
    test_real_world()
