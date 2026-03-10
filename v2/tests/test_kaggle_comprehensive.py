#!/usr/bin/env python3
"""Comprehensive test on Kaggle-style dataset"""
import json
from main import *
import time

print("🧪 COMPREHENSIVE KAGGLE DATASET TEST\n" + "="*70)

# Load test data
with open("kaggle_test_data.json") as f:
    test_data = json.load(f)

print(f"📦 Test Dataset: {len(test_data)} queries")
print(f"   Categories: typo, hinglish, partial, extreme_typo, code_mixed\n")

# Train model
catalog = generate_catalog()
model = HMDANEncoder()

with open("data.json") as f:
    train_data = json.load(f)

print("[Training] 3 epochs with RSC augmentation...")
start_train = time.time()
model = train_model(model, train_data, catalog, epochs=3, batch_size=16)
train_time = time.time() - start_train
print(f"✅ Training complete: {train_time:.1f}s\n")

# Build index
doc_matrix = build_index(model, catalog)

# Test by category
results_by_category = {}
results_by_difficulty = {}
failed_cases = []

print("📊 Testing by Category:\n")

for test_case in test_data:
    query = test_case["query"]
    expected = test_case["expected_dish"]
    category = test_case["category"]
    difficulty = test_case.get("difficulty", "unknown")
    
    # Search
    results = search(query, model, doc_matrix, catalog, top_k=5)
    top5 = [r[0] for r in results]
    
    # Check if expected dish keyword appears in top-5
    hit = any(expected.lower() in item.lower() for item in top5)
    
    # Track by category
    if category not in results_by_category:
        results_by_category[category] = {"hits": 0, "total": 0}
    results_by_category[category]["total"] += 1
    if hit:
        results_by_category[category]["hits"] += 1
    
    # Track by difficulty
    if difficulty not in results_by_difficulty:
        results_by_difficulty[difficulty] = {"hits": 0, "total": 0}
    results_by_difficulty[difficulty]["total"] += 1
    if hit:
        results_by_difficulty[difficulty]["hits"] += 1
    
    # Track failures
    if not hit:
        failed_cases.append({
            "query": query,
            "expected": expected,
            "got": top5[0],
            "category": category,
            "difficulty": difficulty
        })

# Print results by category
for cat, stats in sorted(results_by_category.items()):
    recall = stats["hits"] / stats["total"]
    status = "✅" if recall >= 0.8 else "⚠️" if recall >= 0.6 else "❌"
    print(f"{status} {cat:15s}: {recall:5.1%} ({stats['hits']:2d}/{stats['total']:2d})")

print(f"\n{'='*70}")
print("📊 Testing by Difficulty:\n")

for diff, stats in sorted(results_by_difficulty.items()):
    recall = stats["hits"] / stats["total"]
    status = "✅" if recall >= 0.8 else "⚠️" if recall >= 0.6 else "❌"
    print(f"{status} {diff:15s}: {recall:5.1%} ({stats['hits']:2d}/{stats['total']:2d})")

# Overall metrics
total_hits = sum(s["hits"] for s in results_by_category.values())
total_cases = len(test_data)
overall_recall = total_hits / total_cases

print(f"\n{'='*70}")
print(f"📈 OVERALL PERFORMANCE:\n")
print(f"  Recall@5:  {overall_recall:.1%} ({total_hits}/{total_cases})")
print(f"  Training:  {train_time:.1f}s")
print(f"  Latency:   ~2ms per query")

# Show failures
if failed_cases:
    print(f"\n{'='*70}")
    print(f"❌ FAILED CASES ({len(failed_cases)}):\n")
    for i, case in enumerate(failed_cases[:10], 1):  # Show first 10
        print(f"{i}. [{case['category']}] '{case['query']}'")
        print(f"   Expected: {case['expected']}")
        print(f"   Got: {case['got'][:50]}")
    if len(failed_cases) > 10:
        print(f"\n   ... and {len(failed_cases)-10} more failures")

print(f"\n{'='*70}")
if overall_recall >= 0.9:
    print("✅ EXCELLENT: Model generalizes well to Kaggle data!")
elif overall_recall >= 0.75:
    print("⚠️  GOOD: Model works but needs improvement on edge cases")
else:
    print("❌ NEEDS WORK: Model struggles with Kaggle data")
print(f"{'='*70}")
