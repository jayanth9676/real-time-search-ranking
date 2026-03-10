#!/usr/bin/env python3
"""Test model on external Kaggle-style dataset"""
import json
from main import *

print("🧪 Testing on External Kaggle-Style Dataset\n" + "="*60)

# Load test data
with open("test_data.json") as f:
    test_data = json.load(f)

# Load trained model
catalog = generate_catalog()
model = HMDANEncoder()

# Quick train on original data
with open("data.json") as f:
    train_data = json.load(f)
model = train_model(model, train_data, catalog, epochs=3, batch_size=16)

# Build index
doc_matrix = build_index(model, catalog)

# Test on external data
print("\n📊 Results by Category:\n")
results_by_cat = {"typo": [], "hinglish": [], "clean": []}

for item in test_data:
    query = item["query"]
    target = item["target"]
    category = item["category"]
    
    results = search(query, model, doc_matrix, catalog, top_k=5)
    retrieved = [r[0] for r in results]
    
    # Check if target in top-5
    hit = 1 if target in retrieved else 0
    results_by_cat[category].append(hit)
    
    if not hit:
        print(f"❌ MISS: '{query}' → Expected '{target}'")
        print(f"   Got: {retrieved[0]}")

# Summary
print("\n" + "="*60)
print("📈 Performance by Category:\n")
for cat, hits in results_by_cat.items():
    recall = sum(hits) / len(hits) if hits else 0
    print(f"  {cat.upper():10s}: {recall:.1%} ({sum(hits)}/{len(hits)})")

overall = sum(sum(h) for h in results_by_cat.values()) / sum(len(h) for h in results_by_cat.values())
print(f"\n  OVERALL:    {overall:.1%}")
print("="*60)
