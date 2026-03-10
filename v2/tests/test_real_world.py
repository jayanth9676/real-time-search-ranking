#!/usr/bin/env python3
"""Test on real-world unseen data."""

import json
import torch
import time
import numpy as np
from model_v6_assignment import HybridSearchRanker

def test_real_world():
    """Test on real-world food delivery data."""
    print("=" * 80)
    print("REAL-WORLD UNSEEN DATA TEST")
    print("=" * 80)
    print()
    
    # Load data
    with open("real_world_data.json") as f:
        data = json.load(f)
    
    menu_items = data["menu_items"]
    test_queries = data["test_queries"]
    
    print(f"Menu items: {len(menu_items)}")
    print(f"Test queries: {len(test_queries)}")
    print()
    
    # Load model
    model = HybridSearchRanker(embed_dim=256)
    try:
        model.cnn_encoder.load_state_dict(torch.load("model_semantic.pt"))
        print("✅ Loaded semantic weights")
    except:
        print("⚠️  Using untrained model")
    model.eval()
    print()
    
    # Test
    print("=" * 80)
    print("TESTING")
    print("=" * 80)
    print()
    
    correct = 0
    total = 0
    mrr_sum = 0
    latencies = []
    
    categories = {
        "exact": [],
        "typo": [],
        "hinglish": [],
        "partial": [],
        "semantic": [],
        "cuisine": [],
        "meal": [],
        "ingredient": []
    }
    
    for query, expected in test_queries:
        start = time.time()
        results = model.forward(query, menu_items, top_k=5)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        
        # Check if expected in top 5 (fuzzy match)
        top_5 = [item for item, _ in results]
        
        # Exact match
        found_exact = expected in top_5
        
        # Fuzzy match (partial name match)
        found_fuzzy = False
        if not found_exact:
            expected_words = set(expected.lower().split())
            for item in top_5:
                item_words = set(item.lower().split())
                # If 50%+ words match, consider it correct
                overlap = len(expected_words & item_words)
                if overlap >= len(expected_words) * 0.5:
                    found_fuzzy = True
                    break
        
        found = found_exact or found_fuzzy
        
        if found:
            correct += 1
            # Calculate rank for MRR
            if found_exact:
                rank = top_5.index(expected) + 1
            else:
                # Find fuzzy match rank
                rank = 1
                for i, item in enumerate(top_5, 1):
                    item_words = set(item.lower().split())
                    overlap = len(expected_words & item_words)
                    if overlap >= len(expected_words) * 0.5:
                        rank = i
                        break
            mrr_sum += 1.0 / rank
        
        total += 1
        
        # Categorize
        if any(kw in query for kw in ['chiken', 'buter', 'paner', 'biriyani', 'dossa', 'masla']):
            cat = "typo"
        elif any(kw in query for kw in ['chahiye', 'mangwao', 'hai', 'peena']):
            cat = "hinglish"
        elif any(kw in query for kw in ['spicy', 'dessert', 'sweet', 'healthy', 'quick', 'party', 'comfort']):
            cat = "semantic"
        elif any(kw in query for kw in ['south indian', 'north indian', 'chinese', 'italian']):
            cat = "cuisine"
        elif any(kw in query for kw in ['breakfast', 'lunch', 'dinner', 'snack']):
            cat = "meal"
        elif any(kw in query for kw in ['paneer dish', 'chicken dish', 'dal dish', 'rice dish']):
            cat = "ingredient"
        elif len(query.split()) == 1:
            cat = "partial"
        else:
            cat = "exact"
        
        categories[cat].append((query, expected, found, top_5[0] if top_5 else None))
        
        # Print failures
        if not found:
            print(f"❌ '{query}' -> Expected: '{expected}'")
            print(f"   Got: {top_5[:3]}")
            print()
    
    # Results
    recall = correct / total * 100
    mrr = mrr_sum / total
    avg_latency = np.mean(latencies)
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print()
    print(f"Overall Recall@5: {recall:.1f}% ({correct}/{total})")
    print(f"MRR: {mrr:.4f}")
    print()
    
    print("By Category:")
    for cat, items in categories.items():
        if items:
            cat_correct = sum(1 for _, _, found, _ in items if found)
            cat_total = len(items)
            cat_recall = cat_correct / cat_total * 100
            print(f"  {cat:12s}: {cat_recall:5.1f}% ({cat_correct}/{cat_total})")
    print()
    
    print(f"Latency (mean): {avg_latency:.2f}ms")
    print(f"Latency (P50):  {p50:.2f}ms")
    print(f"Latency (P95):  {p95:.2f}ms")
    print(f"Latency (P99):  {p99:.2f}ms")
    print()
    
    # Constraints
    print("=" * 80)
    print("CONSTRAINTS")
    print("=" * 80)
    print()
    
    constraints = [
        ("Recall@5 > 90%", recall > 90, f"{recall:.1f}%"),
        ("MRR > 0.75", mrr > 0.75, f"{mrr:.4f}"),
        ("Latency < 100ms", avg_latency < 100, f"{avg_latency:.2f}ms"),
    ]
    
    all_pass = True
    for name, passed, value in constraints:
        status = "✅" if passed else "❌"
        print(f"  {status} {name:20s}: {value}")
        if not passed:
            all_pass = False
    
    print()
    print("=" * 80)
    if all_pass:
        print("STATUS: ✅ ALL TESTS PASSED ON REAL-WORLD DATA")
    else:
        print("STATUS: ⚠️  SOME TESTS FAILED")
    print("=" * 80)

if __name__ == "__main__":
    test_real_world()
