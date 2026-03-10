#!/usr/bin/env python3
"""Test with realistic queries matching actual catalog"""
import json
from main import *

print("🧪 Realistic External Dataset Test\n" + "="*60)

# Load catalog to see what's actually available
catalog = generate_catalog()
print(f"\n📦 Catalog has {len(catalog)} items")
print(f"Sample items: {catalog[:5]}\n")

# Create realistic test queries based on actual catalog
test_queries = [
    # Typos - matching actual catalog items
    {"query": "chiken biryani", "expected_contains": "Chicken Biryani"},
    {"query": "paner tikka", "expected_contains": "Paneer Tikka"},
    {"query": "margarita pizza", "expected_contains": "Margherita Pizza"},
    {"query": "gulab jamon", "expected_contains": "Gulab Jamun"},
    {"query": "masla dosa", "expected_contains": "Masala Dosa"},
    
    # Hinglish
    {"query": "kuch meetha", "expected_contains": "Gulab Jamun"},
    {"query": "thoda spicy", "expected_contains": "Spicy"},
    {"query": "healthy salad", "expected_contains": "Salad"},
    
    # Clean
    {"query": "biryani", "expected_contains": "Biryani"},
    {"query": "pizza", "expected_contains": "Pizza"},
    {"query": "dosa", "expected_contains": "Dosa"},
    {"query": "paneer", "expected_contains": "Paneer"},
]

# Train model
with open("data.json") as f:
    train_data = json.load(f)
model = HMDANEncoder()
model = train_model(model, train_data, catalog, epochs=3, batch_size=16)
doc_matrix = build_index(model, catalog)

# Test
print("\n📊 Test Results:\n")
hits = 0
for item in test_queries:
    query = item["query"]
    expected = item["expected_contains"]
    
    results = search(query, model, doc_matrix, catalog, top_k=5)
    top5 = [r[0] for r in results]
    
    # Check if any top-5 contains expected keyword
    hit = any(expected.lower() in r.lower() for r in top5)
    hits += hit
    
    status = "✅" if hit else "❌"
    print(f"{status} '{query}' → {top5[0][:50]}")
    if not hit:
        print(f"   Expected keyword: '{expected}'")
        print(f"   Top-5: {[r[:30] for r in top5]}")

print(f"\n{'='*60}")
print(f"📈 Recall@5: {hits}/{len(test_queries)} = {hits/len(test_queries):.1%}")
print(f"{'='*60}")
