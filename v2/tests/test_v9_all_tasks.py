"""
Comprehensive Test Suite - ALL Tasks & Metrics
===============================================

Tests:
✅ Task A: Query-Restaurant matching
✅ Task B: Query-Dish matching
✅ Task C: Typo-tolerant matching
✅ Semantic understanding
✅ All metrics: Recall@1/5/10, MRR, NDCG, MAP
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
from model_v9_ultimate import UltimateSearchRankerV9
from typing import List, Tuple, Dict

def test_all_tasks():
    """Test ALL three tasks comprehensively."""
    print("=" * 80)
    print("COMPREHENSIVE TEST - ALL TASKS & METRICS")
    print("=" * 80)
    
    # Load model
    model = UltimateSearchRankerV9(embed_dim=128)
    try:
        model.load_state_dict(torch.load("models/model_v9_best.pt"))
        print("\n✅ Loaded trained model")
    except:
        print("\n⚠️  Using untrained model (train first for best results)")
    
    model.eval()
    
    # ========================================================================
    # Task A: Query-Restaurant Matching
    # ========================================================================
    print("\n" + "=" * 80)
    print("TASK A: QUERY-RESTAURANT MATCHING")
    print("=" * 80)
    
    restaurants = [
        "Salad Days - Fresh & Healthy",
        "Biryani House - Authentic Indian",
        "Pizza Corner - Italian Delights",
        "Tandoor Express - Grilled Specialties",
        "Green Bowl - Vegan Paradise",
        "Spice Route - Traditional Indian",
        "Burger King - Fast Food",
        "Sushi Bar - Japanese Cuisine",
        "Taco Bell - Mexican Food",
        "Pasta House - Italian Restaurant"
    ]
    
    restaurant_queries = [
        ("healthy salad lunch", "Salad Days - Fresh & Healthy", "semantic"),
        ("indian restaurant", "Biryani House - Authentic Indian", "cuisine"),
        ("vegan food", "Green Bowl - Vegan Paradise", "dietary"),
        ("pizza corner", "Pizza Corner - Italian Delights", "exact"),
        ("grilled food", "Tandoor Express - Grilled Specialties", "attribute"),
    ]
    
    task_a_results = evaluate_task(model, restaurant_queries, restaurants, "Restaurant")
    
    # ========================================================================
    # Task B: Query-Dish Matching
    # ========================================================================
    print("\n" + "=" * 80)
    print("TASK B: QUERY-DISH MATCHING")
    print("=" * 80)
    
    dishes = [
        "Chicken Biryani",
        "Paneer Tikka Masala - Extra Hot",
        "Margherita Pizza",
        "Caesar Salad - Fresh & Healthy",
        "Butter Chicken - Mild",
        "Veg Burger - Quick Meal",
        "Sushi Roll - Fresh Fish",
        "Spicy Tacos",
        "Pasta Alfredo - Creamy",
        "Dal Makhani - Protein Rich",
        "Masala Dosa - Crispy",
        "Grilled Chicken - Lean Protein",
        "Vegan Bowl - Organic",
        "Cheese Pizza - Classic",
        "Chicken Tikka - Smoky Grilled"
    ]
    
    dish_queries = [
        ("spicy paneer", "Paneer Tikka Masala - Extra Hot", "semantic"),
        ("healthy salad", "Caesar Salad - Fresh & Healthy", "semantic"),
        ("protein rich food", "Dal Makhani - Protein Rich", "semantic"),
        ("chicken biryani", "Chicken Biryani", "exact"),
        ("creamy pasta", "Pasta Alfredo - Creamy", "semantic"),
        ("vegan food", "Vegan Bowl - Organic", "dietary"),
        ("grilled chicken", "Grilled Chicken - Lean Protein", "exact"),
        ("quick meal", "Veg Burger - Quick Meal", "attribute"),
    ]
    
    task_b_results = evaluate_task(model, dish_queries, dishes, "Dish")
    
    # ========================================================================
    # Task C: Typo-Tolerant Matching
    # ========================================================================
    print("\n" + "=" * 80)
    print("TASK C: TYPO-TOLERANT MATCHING")
    print("=" * 80)
    
    typo_queries = [
        ("chiken biryani", "Chicken Biryani", "substitution"),
        ("paner tikka", "Paneer Tikka Masala - Extra Hot", "deletion"),
        ("pizzza", "Margherita Pizza", "insertion"),
        ("buter chicken", "Butter Chicken - Mild", "substitution"),
        ("caeser salad", "Caesar Salad - Fresh & Healthy", "transposition"),
        ("veg burgr", "Veg Burger - Quick Meal", "deletion"),
        ("sushii roll", "Sushi Roll - Fresh Fish", "insertion"),
        ("chiken biryni", "Chicken Biryani", "multi-typo"),
        ("paner tika masla", "Paneer Tikka Masala - Extra Hot", "multi-typo"),
    ]
    
    task_c_results = evaluate_task(model, typo_queries, dishes, "Typo")
    
    # ========================================================================
    # Overall Results
    # ========================================================================
    print("\n" + "=" * 80)
    print("OVERALL RESULTS")
    print("=" * 80)
    
    all_results = {
        "Task A (Restaurant)": task_a_results,
        "Task B (Dish)": task_b_results,
        "Task C (Typo)": task_c_results
    }
    
    print("\n📊 Performance by Task:")
    for task_name, results in all_results.items():
        print(f"\n{task_name}:")
        print(f"  Recall@1:  {results['recall@1']:.1%}")
        print(f"  Recall@5:  {results['recall@5']:.1%}")
        print(f"  Recall@10: {results['recall@10']:.1%}")
        print(f"  MRR:       {results['mrr']:.4f}")
        print(f"  NDCG@5:    {results['ndcg@5']:.4f}")
        print(f"  MAP:       {results['map']:.4f}")
    
    # Aggregate metrics
    avg_recall_5 = np.mean([r['recall@5'] for r in all_results.values()])
    avg_mrr = np.mean([r['mrr'] for r in all_results.values()])
    
    print(f"\n📈 Aggregate Metrics:")
    print(f"  Average Recall@5: {avg_recall_5:.1%}")
    print(f"  Average MRR:      {avg_mrr:.4f}")
    
    # Pass/Fail
    print("\n" + "=" * 80)
    if avg_recall_5 >= 0.90:
        print("✅ TEST PASSED (Recall@5 >= 90%)")
    else:
        print(f"⚠️  Recall@5 = {avg_recall_5:.1%} (Target: 90%)")
        print("   Train the model for better results: python models/train_v9_complete.py")
    print("=" * 80)


def evaluate_task(model, queries: List[Tuple[str, str, str]], 
                 candidates: List[str], task_name: str) -> Dict[str, float]:
    """Evaluate a specific task with all metrics."""
    
    metrics = {
        "recall@1": [], "recall@5": [], "recall@10": [],
        "mrr": [], "ndcg@5": [], "ndcg@10": [], "map": []
    }
    
    print(f"\nTest queries: {len(queries)}")
    print(f"Candidates: {len(candidates)}")
    
    with torch.no_grad():
        for query, expected, query_type in queries:
            results = model.forward(query, candidates, top_k=10)
            predicted_items = [item for item, _ in results]
            
            # Check if expected in results (fuzzy match)
            found_at = -1
            for i, item in enumerate(predicted_items):
                if expected.lower() in item.lower() or item.lower() in expected.lower():
                    found_at = i
                    break
            
            # Recall@K
            metrics["recall@1"].append(1.0 if found_at == 0 else 0.0)
            metrics["recall@5"].append(1.0 if 0 <= found_at < 5 else 0.0)
            metrics["recall@10"].append(1.0 if 0 <= found_at < 10 else 0.0)
            
            # MRR
            if found_at >= 0:
                metrics["mrr"].append(1.0 / (found_at + 1))
            else:
                metrics["mrr"].append(0.0)
            
            # NDCG & MAP
            relevance = [1.0 if i == found_at else 0.0 for i in range(len(predicted_items))]
            metrics["ndcg@5"].append(ndcg_at_k(relevance, 5))
            metrics["ndcg@10"].append(ndcg_at_k(relevance, 10))
            metrics["map"].append(average_precision(relevance))
            
            # Print example
            if len(metrics["recall@5"]) <= 3:
                print(f"\nExample {len(metrics['recall@5'])}:")
                print(f"  Query: '{query}' ({query_type})")
                print(f"  Expected: '{expected}'")
                print(f"  Top 3:")
                for i, (item, score) in enumerate(results[:3], 1):
                    marker = "✅" if i-1 == found_at else "  "
                    print(f"    {marker} {i}. {item:40s} (score: {score:.4f})")
    
    return {k: np.mean(v) for k, v in metrics.items()}


def ndcg_at_k(relevance: List[float], k: int) -> float:
    """Compute NDCG@K."""
    relevance = relevance[:k]
    if sum(relevance) == 0:
        return 0.0
    
    dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevance))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, int(sum(relevance)))))
    
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(relevance: List[float]) -> float:
    """Compute Average Precision."""
    if sum(relevance) == 0:
        return 0.0
    
    precisions = []
    num_relevant = 0
    
    for i, rel in enumerate(relevance):
        if rel > 0:
            num_relevant += 1
            precisions.append(num_relevant / (i + 1))
    
    return np.mean(precisions) if precisions else 0.0


if __name__ == "__main__":
    test_all_tasks()
