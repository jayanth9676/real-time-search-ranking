"""
v6.0 Comprehensive Test - Measure Recall@5
"""

import torch
import numpy as np
import time
from model_v6_assignment import HybridSearchRanker

def comprehensive_test():
    print("=" * 80)
    print("v6.0 COMPREHENSIVE TEST - RECALL MEASUREMENT")
    print("=" * 80)
    
    # Initialize model
    model = HybridSearchRanker(embed_dim=128)
    model.eval()
    
    # Test dataset
    items = [
        "Chicken Biryani", "Mutton Biryani", "Veg Biryani", "Egg Biryani",
        "Butter Chicken", "Chicken Tikka Masala", "Paneer Tikka", "Chicken Tikka",
        "Dal Makhani", "Dal Tadka", "Dal Fry", "Palak Paneer",
        "Masala Dosa", "Plain Dosa", "Rava Dosa", "Onion Dosa",
        "Idli Sambar", "Vada Sambar", "Medu Vada", "Sambar Vada",
        "Chole Bhature", "Pav Bhaji", "Vada Pav", "Misal Pav",
        "Tandoori Chicken", "Chicken Kebab", "Seekh Kebab", "Paneer Kebab",
        "Fried Rice", "Hakka Noodles", "Schezwan Noodles", "Manchurian",
        "Pizza Margherita", "Cheese Pizza", "Pepperoni Pizza", "Veggie Pizza",
        "Burger", "Cheese Burger", "Veg Burger", "Chicken Burger",
        "Pasta Alfredo", "Pasta Arrabiata", "Mac and Cheese", "Penne Pasta",
        "Gulab Jamun", "Rasgulla", "Jalebi", "Kheer",
        "Ice Cream", "Chocolate Cake", "Brownie", "Cheesecake"
    ]
    
    # Test cases: (query, expected_item, category)
    test_cases = [
        # Exact matches
        ("chicken biryani", "Chicken Biryani", "exact"),
        ("butter chicken", "Butter Chicken", "exact"),
        ("masala dosa", "Masala Dosa", "exact"),
        ("paneer tikka", "Paneer Tikka", "exact"),
        ("dal makhani", "Dal Makhani", "exact"),
        
        # Typos
        ("chiken biryni", "Chicken Biryani", "typo"),
        ("buter chiken", "Butter Chicken", "typo"),
        ("masla dosa", "Masala Dosa", "typo"),
        ("paner tikka", "Paneer Tikka", "typo"),
        ("dal makhni", "Dal Makhani", "typo"),
        ("chese pizza", "Cheese Pizza", "typo"),
        ("veg burgar", "Veg Burger", "typo"),
        
        # Hinglish
        ("biryani chahiye", "Chicken Biryani", "hinglish"),
        ("dosa order karo", "Masala Dosa", "hinglish"),
        ("pizza mangwao", "Pizza Margherita", "hinglish"),
        ("burger khana hai", "Burger", "hinglish"),
        
        # Partial matches
        ("biryani", "Chicken Biryani", "partial"),
        ("chicken", "Chicken Biryani", "partial"),
        ("dosa", "Masala Dosa", "partial"),
        ("pizza", "Pizza Margherita", "partial"),
        ("burger", "Burger", "partial"),
        
        # Semantic
        ("spicy chicken", "Chicken Tikka Masala", "semantic"),
        ("rice dish", "Fried Rice", "semantic"),
        ("dessert", "Gulab Jamun", "semantic"),
    ]
    
    print(f"\nTest dataset: {len(items)} items")
    print(f"Test cases: {len(test_cases)} queries")
    
    # Measure Recall@5
    print("\n" + "=" * 80)
    print("RECALL@5 MEASUREMENT")
    print("=" * 80)
    
    results_by_category = {
        "exact": {"correct": 0, "total": 0},
        "typo": {"correct": 0, "total": 0},
        "hinglish": {"correct": 0, "total": 0},
        "partial": {"correct": 0, "total": 0},
        "semantic": {"correct": 0, "total": 0},
    }
    
    total_correct = 0
    total_queries = len(test_cases)
    total_mrr = 0.0
    
    with torch.no_grad():
        for query, expected, category in test_cases:
            results = model.forward(query, items, top_k=5)
            predicted_items = [item for item, _ in results]
            
            # Check if expected in top-5
            correct = expected in predicted_items
            if correct:
                total_correct += 1
                results_by_category[category]["correct"] += 1
                
                # Calculate MRR
                rank = predicted_items.index(expected) + 1
                total_mrr += 1.0 / rank
            
            results_by_category[category]["total"] += 1
            
            # Print failures
            if not correct:
                print(f"  ❌ Query: '{query}' -> Expected: '{expected}'")
                print(f"     Got: {predicted_items[:3]}")
    
    # Overall Recall@5 and MRR
    overall_recall = total_correct / total_queries
    overall_mrr = total_mrr / total_queries
    print(f"\n{'='*80}")
    print(f"OVERALL RECALL@5: {overall_recall*100:.1f}% ({total_correct}/{total_queries})")
    print(f"OVERALL MRR: {overall_mrr:.4f}")
    print(f"{'='*80}")
    
    # Category breakdown
    print("\nRecall@5 by Category:")
    for category, stats in results_by_category.items():
        if stats["total"] > 0:
            recall = stats["correct"] / stats["total"]
            print(f"  {category.capitalize():12s}: {recall*100:5.1f}% ({stats['correct']}/{stats['total']})")
    
    # Latency benchmark
    print("\n" + "=" * 80)
    print("LATENCY BENCHMARK (500 items)")
    print("=" * 80)
    
    items_500 = items * 10
    items_500 = items_500[:500]
    
    latencies = []
    with torch.no_grad():
        for query, _, _ in test_cases[:10]:
            start = time.time()
            _ = model.forward(query, items_500, top_k=5)
            end = time.time()
            latencies.append((end - start) * 1000)
    
    print(f"  Mean: {np.mean(latencies):.2f} ms")
    print(f"  P50:  {np.percentile(latencies, 50):.2f} ms")
    print(f"  P95:  {np.percentile(latencies, 95):.2f} ms")
    print(f"  P99:  {np.percentile(latencies, 99):.2f} ms")
    
    # Final summary
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    
    total_params = sum(p.numel() for p in model.cnn_encoder.parameters())
    
    constraints = [
        ("Recall@5 > 90%", overall_recall > 0.90, f"{overall_recall*100:.1f}%"),
        ("MRR > 0.75", overall_mrr > 0.75, f"{overall_mrr:.4f}"),
        ("Batch Latency < 100ms", np.mean(latencies) < 100, f"{np.mean(latencies):.1f} ms"),
        ("Parameters < 10M", total_params < 10_000_000, f"{total_params:,}"),
        ("Model Size < 20MB", total_params * 4 / 1024 / 1024 < 20, f"{total_params * 4 / 1024 / 1024:.1f} MB"),
        ("Typo Recall > 90%", results_by_category["typo"]["correct"] / results_by_category["typo"]["total"] > 0.90, 
         f"{results_by_category['typo']['correct'] / results_by_category['typo']['total'] * 100:.1f}%"),
    ]
    
    all_passed = True
    for name, passed, value in constraints:
        status = "✅" if passed else "❌"
        print(f"  {status} {name:25s}: {value}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 80)
    if all_passed:
        print("STATUS: ✅ ALL TESTS PASSED - READY FOR SUBMISSION")
    else:
        print("STATUS: ⚠️  SOME TESTS FAILED - REVIEW NEEDED")
    print("=" * 80)
    
    return all_passed

if __name__ == "__main__":
    success = comprehensive_test()
    exit(0 if success else 1)
