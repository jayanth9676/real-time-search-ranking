"""
v8.0 Comprehensive Test Suite
==============================

Tests:
✅ Large realistic test set (1000+ items)
✅ Diverse query types
✅ Real-world performance
✅ Latency benchmarks
✅ Thread safety
✅ Error handling
"""

import torch
import numpy as np
import time
import threading
from model_v8_sota import HybridSearchRankerV8
from typing import List, Tuple

def generate_realistic_catalog(size: int = 1000) -> List[str]:
    """Generate realistic food catalog."""
    base_items = [
        "Chicken Biryani", "Mutton Biryani", "Veg Biryani", "Egg Biryani",
        "Butter Chicken", "Chicken Tikka Masala", "Paneer Tikka",
        "Dal Makhani", "Dal Tadka", "Palak Paneer",
        "Masala Dosa", "Plain Dosa", "Rava Dosa",
        "Idli Sambar", "Vada Sambar", "Medu Vada",
        "Chole Bhature", "Pav Bhaji", "Vada Pav",
        "Pizza Margherita", "Cheese Pizza", "Pepperoni Pizza",
        "Burger", "Cheese Burger", "Veg Burger",
        "Pasta Alfredo", "Mac and Cheese",
        "Fried Rice", "Hakka Noodles", "Manchurian",
        "Gulab Jamun", "Rasgulla", "Jalebi",
    ]
    
    # Expand with variations
    items = []
    for item in base_items:
        items.append(item)
        items.append(f"Special {item}")
        items.append(f"{item} Combo")
        items.append(f"Mini {item}")
        items.append(f"Family Pack {item}")
    
    # Add more items to reach target size
    while len(items) < size:
        base = np.random.choice(base_items)
        prefix = np.random.choice(["Deluxe", "Premium", "Classic", "Spicy", "Mild"])
        items.append(f"{prefix} {base}")
    
    return items[:size]


def generate_test_queries() -> List[Tuple[str, str, str]]:
    """Generate diverse test queries with expected results."""
    return [
        # Exact matches
        ("chicken biryani", "Chicken Biryani", "exact"),
        ("butter chicken", "Butter Chicken", "exact"),
        ("masala dosa", "Masala Dosa", "exact"),
        ("paneer tikka", "Paneer Tikka", "exact"),
        ("dal makhani", "Dal Makhani", "exact"),
        
        # Typos (single character)
        ("chiken biryani", "Chicken Biryani", "typo_single"),
        ("buter chicken", "Butter Chicken", "typo_single"),
        ("masla dosa", "Masala Dosa", "typo_single"),
        ("paner tikka", "Paneer Tikka", "typo_single"),
        
        # Typos (multiple characters)
        ("chiken biryni", "Chicken Biryani", "typo_multi"),
        ("buter chiken", "Butter Chicken", "typo_multi"),
        ("masla dosa", "Masala Dosa", "typo_multi"),
        
        # Missing characters
        ("chcken biryani", "Chicken Biryani", "typo_deletion"),
        ("butr chicken", "Butter Chicken", "typo_deletion"),
        
        # Extra characters
        ("chickken biryani", "Chicken Biryani", "typo_insertion"),
        ("buttter chicken", "Butter Chicken", "typo_insertion"),
        
        # Hinglish
        ("biryani chahiye", "Chicken Biryani", "hinglish"),
        ("dosa order karo", "Masala Dosa", "hinglish"),
        ("pizza mangwao", "Pizza Margherita", "hinglish"),
        
        # Partial matches
        ("biryani", "Chicken Biryani", "partial"),
        ("chicken", "Chicken Biryani", "partial"),
        ("dosa", "Masala Dosa", "partial"),
        ("pizza", "Pizza Margherita", "partial"),
        
        # Case variations
        ("CHICKEN BIRYANI", "Chicken Biryani", "case_upper"),
        ("ChIcKeN bIrYaNi", "Chicken Biryani", "case_mixed"),
        
        # Phonetic variations
        ("chikan biryani", "Chicken Biryani", "phonetic"),
        ("pitza", "Pizza Margherita", "phonetic"),
    ]


def test_comprehensive():
    """Comprehensive test with realistic catalog."""
    print("=" * 80)
    print("v8.0 COMPREHENSIVE TEST")
    print("=" * 80)
    
    # Generate catalog
    print("\n📊 Generating test data...")
    catalog = generate_realistic_catalog(size=1000)
    test_queries = generate_test_queries()
    
    print(f"Catalog size: {len(catalog)} items")
    print(f"Test queries: {len(test_queries)}")
    
    # Initialize model
    print("\n🏗️ Initializing model...")
    model = HybridSearchRankerV8(embed_dim=128)
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")
    
    # Test
    print("\n🧪 Testing...")
    results_by_category = {}
    total_correct = 0
    total_mrr = 0
    latencies = []
    
    with torch.no_grad():
        for query, expected, category in test_queries:
            start = time.time()
            results = model.forward(query, catalog, top_k=5)
            latency = (time.time() - start) * 1000
            latencies.append(latency)
            
            predicted_items = [item for item, _ in results]
            
            # Check if expected in top-5
            correct = any(expected.lower() in item.lower() for item in predicted_items)
            
            if category not in results_by_category:
                results_by_category[category] = {"correct": 0, "total": 0}
            
            results_by_category[category]["total"] += 1
            if correct:
                results_by_category[category]["correct"] += 1
                total_correct += 1
            
            # MRR
            for rank, item in enumerate(predicted_items, 1):
                if expected.lower() in item.lower():
                    total_mrr += 1.0 / rank
                    break
    
    # Results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    print("\n📊 Recall@5 by Category:")
    for category, stats in sorted(results_by_category.items()):
        recall = stats["correct"] / stats["total"]
        print(f"  {category:20s}: {recall:6.1%} ({stats['correct']}/{stats['total']})")
    
    overall_recall = total_correct / len(test_queries)
    overall_mrr = total_mrr / len(test_queries)
    
    print(f"\n📈 Overall Metrics:")
    print(f"  Recall@5: {overall_recall:.1%}")
    print(f"  MRR:      {overall_mrr:.4f}")
    
    print(f"\n⚡ Latency (1000 items):")
    print(f"  Mean:  {np.mean(latencies):.1f}ms")
    print(f"  P50:   {np.percentile(latencies, 50):.1f}ms")
    print(f"  P95:   {np.percentile(latencies, 95):.1f}ms")
    print(f"  P99:   {np.percentile(latencies, 99):.1f}ms")
    
    # Pass/Fail
    print("\n" + "=" * 80)
    if overall_recall >= 0.90:
        print("✅ TEST PASSED (Recall@5 >= 90%)")
    else:
        print(f"❌ TEST FAILED (Recall@5 = {overall_recall:.1%} < 90%)")
    print("=" * 80)


def test_thread_safety():
    """Test thread safety of caches."""
    print("\n" + "=" * 80)
    print("THREAD SAFETY TEST")
    print("=" * 80)
    
    model = HybridSearchRankerV8(embed_dim=128)
    model.eval()
    
    catalog = generate_realistic_catalog(size=100)
    queries = ["chicken biryani", "butter chicken", "masala dosa"] * 10
    
    results = []
    errors = []
    
    def worker():
        try:
            for query in queries:
                with torch.no_grad():
                    res = model.forward(query, catalog, top_k=5)
                    results.append(len(res))
        except Exception as e:
            errors.append(str(e))
    
    # Run 10 threads concurrently
    threads = [threading.Thread(target=worker) for _ in range(10)]
    
    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start
    
    print(f"\n✅ Completed {len(results)} requests in {elapsed:.2f}s")
    print(f"   Throughput: {len(results)/elapsed:.1f} req/s")
    
    if errors:
        print(f"❌ Errors: {len(errors)}")
        for err in errors[:5]:
            print(f"   {err}")
    else:
        print("✅ No errors - thread-safe!")


def test_error_handling():
    """Test error handling."""
    print("\n" + "=" * 80)
    print("ERROR HANDLING TEST")
    print("=" * 80)
    
    model = HybridSearchRankerV8(embed_dim=128)
    model.eval()
    
    test_cases = [
        ("", ["item1", "item2"], "Empty query"),
        ("query", [], "Empty candidates"),
        ("   ", ["item1"], "Whitespace query"),
        ("query", [""], "Empty candidate"),
    ]
    
    passed = 0
    for query, candidates, description in test_cases:
        try:
            with torch.no_grad():
                results = model.forward(query, candidates, top_k=5)
            print(f"✅ {description}: Handled gracefully (returned {len(results)} results)")
            passed += 1
        except Exception as e:
            print(f"❌ {description}: {type(e).__name__}: {e}")
    
    print(f"\n{passed}/{len(test_cases)} tests passed")


if __name__ == "__main__":
    test_comprehensive()
    test_thread_safety()
    test_error_handling()
