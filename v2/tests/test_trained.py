#!/usr/bin/env python3
"""Test trained model."""

import torch
from model_v6_assignment import HybridSearchRanker

def test_trained():
    print("=" * 80)
    print("TESTING TRAINED MODEL")
    print("=" * 80)
    print()
    
    # Load model
    model = HybridSearchRanker(embed_dim=256)
    try:
        model.cnn_encoder.load_state_dict(torch.load("model_semantic.pt"))
        print("✅ Loaded semantic weights: model_semantic.pt")
    except:
        try:
            model.cnn_encoder.load_state_dict(torch.load("model_best.pt"))
            print("✅ Loaded trained weights: model_best.pt")
        except:
            print("⚠️  No trained weights found, using untrained model")
    
    model.eval()
    print()
    
    # Test items
    items = [
        "Chicken Biryani", "Mutton Biryani", "Veg Biryani",
        "Butter Chicken", "Tandoori Chicken", "Chicken Tikka",
        "Masala Dosa", "Plain Dosa",
        "Dal Makhani", "Paneer Tikka",
        "Gulab Jamun", "Rasgulla",
        "Veg Burger", "Pasta Arrabiata"
    ]
    
    # Test queries
    test_cases = [
        ("chiken biryni", "Chicken Biryani", "Typo"),
        ("butter chicken", "Butter Chicken", "Exact"),
        ("dosa", "Masala Dosa", "Partial"),
        ("spicy chicken", "Chicken Tikka", "Semantic"),
        ("dessert", "Gulab Jamun", "Semantic"),
    ]
    
    print("TEST RESULTS")
    print("-" * 80)
    
    correct = 0
    for query, expected, category in test_cases:
        results = model.forward(query, items, top_k=3)
        top_item = results[0][0]
        
        if top_item == expected:
            status = "✅"
            correct += 1
        else:
            status = "❌"
        
        print(f"{status} [{category:8s}] '{query}'")
        print(f"   Expected: {expected}")
        print(f"   Got:      {top_item} (score: {results[0][1]:.4f})")
        for i, (item, score) in enumerate(results[1:], 2):
            print(f"            {i}. {item} ({score:.4f})")
        print()
    
    accuracy = correct / len(test_cases) * 100
    print("=" * 80)
    print(f"ACCURACY: {accuracy:.1f}% ({correct}/{len(test_cases)})")
    print("=" * 80)

if __name__ == "__main__":
    test_trained()
