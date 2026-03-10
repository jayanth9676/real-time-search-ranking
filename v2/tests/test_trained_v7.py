"""Test trained model on realistic queries."""

import torch
import numpy as np
import time
import sys
sys.path.insert(0, 'src')
from model_v7_optimized import FastSearchRanker


def test_trained_model():
    print("=" * 70)
    print("TESTING TRAINED MODEL - v7.1")
    print("=" * 70)
    
    # Load model
    model = FastSearchRanker(embed_dim=128, use_cnn=True)
    try:
        model.load_state_dict(torch.load('models/model_v7_fast.pt', map_location='cpu'))
        print("\n✅ Loaded trained weights")
    except:
        print("\n⚠️  No trained weights found, using untrained model")
    
    model.eval()
    
    # Test catalog
    catalog = [
        "Chicken Biryani", "Mutton Biryani", "Veg Biryani", "Egg Biryani",
        "Butter Chicken", "Chicken Tikka Masala", "Tandoori Chicken",
        "Paneer Tikka", "Paneer Butter Masala", "Palak Paneer",
        "Dal Makhani", "Dal Tadka", "Rajma",
        "Masala Dosa", "Plain Dosa", "Rava Dosa",
        "Idli Sambar", "Medu Vada", "Pongal",
        "Pav Bhaji", "Vada Pav", "Chole Bhature",
        "Hakka Noodles", "Fried Rice", "Manchurian",
        "Pizza Margherita", "Cheese Pizza",
        "Burger", "Veg Burger",
        "Pasta Alfredo", "Mac and Cheese",
        "Gulab Jamun", "Rasgulla", "Jalebi"
    ]
    
    # Test queries
    test_cases = [
        ("chicken biryani", "Chicken Biryani", "exact"),
        ("chiken biryni", "Chicken Biryani", "typo"),
        ("buter chiken", "Butter Chicken", "typo"),
        ("masla dosa", "Masala Dosa", "typo"),
        ("biryani", "Chicken Biryani", "partial"),
        ("pizza", "Pizza Margherita", "partial"),
        ("paneer", "Paneer Tikka", "partial"),
    ]
    
    print(f"\nCatalog: {len(catalog)} items")
    print(f"Test queries: {len(test_cases)}")
    
    # Evaluate
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    correct = 0
    total_mrr = 0
    
    with torch.no_grad():
        for query, expected, category in test_cases:
            results = model.forward(query, catalog, top_k=5)
            predicted = [item for item, score in results]
            
            # Check recall
            found = any(expected.lower() in p.lower() for p in predicted)
            if found:
                correct += 1
                # Calculate MRR
                for rank, item in enumerate(predicted, 1):
                    if expected.lower() in item.lower():
                        total_mrr += 1.0 / rank
                        break
            
            # Print result
            status = "✅" if found else "❌"
            print(f"{status} [{category:8s}] '{query}' → {predicted[0]}")
    
    recall = correct / len(test_cases)
    mrr = total_mrr / len(test_cases)
    
    print("\n" + "=" * 70)
    print(f"Recall@5: {recall*100:.1f}% ({correct}/{len(test_cases)})")
    print(f"MRR: {mrr:.4f}")
    print("=" * 70)
    
    # Latency test
    print("\n" + "=" * 70)
    print("LATENCY TEST")
    print("=" * 70)
    
    latencies = []
    with torch.no_grad():
        for query, _, _ in test_cases:
            start = time.time()
            _ = model.forward(query, catalog, top_k=5)
            latencies.append((time.time() - start) * 1000)
    
    print(f"Catalog: {len(catalog)} items")
    print(f"Mean: {np.mean(latencies):.2f} ms")
    print(f"P95: {np.percentile(latencies, 95):.2f} ms")
    
    # Model stats
    print("\n" + "=" * 70)
    print("MODEL STATS")
    print("=" * 70)
    
    total_params = sum(p.numel() for p in model.cnn.parameters())
    print(f"Parameters: {total_params:,}")
    print(f"Model Size: {total_params * 4 / 1024 / 1024:.2f} MB")
    
    print("\n" + "=" * 70)
    print("✅ EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_trained_model()
