"""
real_world_test/test_real_world.py
====================================
Out-of-Distribution Evaluation of SwiggyRanker v1.0
using REAL Kaggle data from:
  - abhijitdahatonde/swiggy-restuarant-dataset  (14K downloads, CC0)

The model was trained on 108 synthetic seed queries + augmented variants
drawn from a handcrafted catalog of 131 entities.

This test uses REAL Swiggy restaurant names and real cuisine types
that were NEVER seen during training -- a true held-out OOD evaluation.

Test protocol:
  1. Extract up to 200 unique real restaurant names + cuisine types from Swiggy CSV
  2. Build a FRESH extended entity catalog: real names + training catalog
  3. Re-encode with the trained model (weights unchanged) -- new index
  4. For each of 5 test query categories (N=50+ queries):
     - Exact restaurant name query
     - Cuisine type query (e.g. "Biryani")
     - Attribute query  (e.g. "cheap fast food under 300")
     - Typo query       (auto-generated from entity names)
     - Semantic query   (e.g. "dinner with family")
  5. Report Recall@1, Recall@5, MRR per category
  6. Latency: 500-item scoring (extended catalog)
  7. Print examples of right/wrong retrievals for qualitative analysis

Usage:
    python real_world_test/test_real_world.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import json
import time
import random
import re
import math
import torch
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

from src.train   import load_checkpoint
from src.indexer import EmbeddingIndex
from src.ranker  import SwiggyRanker, TypoNormalizer
from src.data    import ENTITY_CATALOG

# ────────────────────────────────────────────────────────────
# Reproducibility
# ────────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ────────────────────────────────────────────────────────────
# Helper: metric functions
# ────────────────────────────────────────────────────────────
def recall_at_k(retrieved, relevant, k):
    return float(relevant in retrieved[:k])

def mrr(retrieved, relevant):
    for i, e in enumerate(retrieved):
        if e == relevant:
            return 1.0 / (i + 1)
    return 0.0

def ndcg_at_k(retrieved, relevant, k):
    for i, e in enumerate(retrieved[:k]):
        if e == relevant:
            return 1.0 / math.log2(i + 2)
    return 0.0

def agg_metrics(records):
    if not records:
        return {}
    keys = records[0].keys()
    return {k: round(sum(r[k] for r in records) / len(records), 4) for k in keys}

# ────────────────────────────────────────────────────────────
# Step 1: Load real Swiggy data
# ────────────────────────────────────────────────────────────
SWIGGY_CSV = os.path.join(os.path.dirname(__file__), "swiggy_kaggle", "swiggy.csv")

def load_swiggy_data(max_restaurants=200) -> List[Dict]:
    """Load real restaurant records from Kaggle Swiggy dataset."""
    rows = []
    seen_names = set()
    with open(SWIGGY_CSV, encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get('Restaurant', '').strip()
            food_type = row.get('Food type', '').strip()
            city = row.get('City', '').strip()
            rating = row.get('Avg ratings', '0')
            try:
                rating_f = float(rating)
            except:
                rating_f = 0.0

            if not name or name in seen_names:
                continue
            if not food_type:
                continue

            seen_names.add(name)
            rows.append({
                'name': name,
                'food_types': [f.strip() for f in food_type.split(',') if f.strip()],
                'city': city,
                'rating': rating_f,
            })
            if len(rows) >= max_restaurants:
                break

    print(f"  Loaded {len(rows)} real Swiggy restaurants from Kaggle")
    return rows

# ────────────────────────────────────────────────────────────
# Step 2: Build extended entity catalog
# ────────────────────────────────────────────────────────────
def build_real_catalog(swiggy_rows: List[Dict]) -> List[str]:
    """Create a combined catalog: training entities + real Swiggy restaurants."""
    real_entities = []
    for row in swiggy_rows:
        # Add the restaurant itself
        entity = f"[REST] {row['name']}"
        real_entities.append(entity)

    # Combine with training catalog (deduplicated)
    training_set = set(ENTITY_CATALOG)
    combined = list(ENTITY_CATALOG)
    for e in real_entities:
        if e not in training_set:
            combined.append(e)
            training_set.add(e)

    print(f"  Extended catalog: {len(ENTITY_CATALOG)} training + {len(real_entities)} real = {len(combined)} total")
    return combined

# ────────────────────────────────────────────────────────────
# Step 3: Generate real-world test queries
# ────────────────────────────────────────────────────────────
def simple_typo(word: str) -> str:
    """Generate a realistic keyboard-adjacent typo for one word."""
    keyboard_map = {
        'a': 'sq', 'b': 'vn', 'c': 'xv', 'd': 'sf', 'e': 'wr',
        'f': 'dg', 'g': 'fh', 'h': 'gj', 'i': 'uo', 'j': 'hk',
        'k': 'jl', 'l': 'km', 'm': 'nk', 'n': 'bm', 'o': 'ip',
        'p': 'ol', 'r': 'et', 's': 'ad', 't': 'ry', 'u': 'yi',
        'v': 'cb', 'w': 'qe', 'x': 'zc', 'y': 'tu', 'z': 'xa',
    }
    if len(word) < 4:
        return word
    chars = list(word.lower())
    # Pick a non-boundary character to substitute
    idx = random.randint(1, len(chars) - 2)
    c = chars[idx]
    if c in keyboard_map and keyboard_map[c]:
        chars[idx] = random.choice(keyboard_map[c])
    return ''.join(chars)

def generate_real_world_queries(swiggy_rows: List[Dict], n_per_category: int = 10) -> List[Dict]:
    """
    Generate 5 categories of test queries from real data.
    Each test item: {query, target_entity, category}
    """
    queries = []

    # Filter to restaurants with at least 1 food type
    good_rows = [r for r in swiggy_rows if r['food_types'] and len(r['name'].split()) >= 2]
    random.shuffle(good_rows)

    # ── Category 1: Exact restaurant name match ──
    for row in good_rows[:n_per_category]:
        entity = f"[REST] {row['name']}"
        queries.append({
            'query':         row['name'].lower(),
            'target_entity': entity,
            'category':      'exact_restaurant_name',
        })

    # ── Category 2: Cuisine/food-type query ──
    cuisine_groups = defaultdict(list)
    for row in good_rows:
        for ft in row['food_types'][:2]:
            cuisine_groups[ft.lower()].append(row)

    common_cuisines = [c for c, rows in cuisine_groups.items() if len(rows) >= 2]
    common_cuisines = common_cuisines[:n_per_category]
    for cuisine in common_cuisines:
        row = random.choice(cuisine_groups[cuisine])
        entity = f"[REST] {row['name']}"
        # Natural language cuisine query
        templates = [
            f"{cuisine} restaurant",
            f"order {cuisine}",
            f"good {cuisine} food",
            f"best {cuisine} near me",
        ]
        queries.append({
            'query':         random.choice(templates),
            'target_entity': entity,
            'category':      'cuisine_type_query',
        })

    # ── Category 3: Attribute query ──
    for row in good_rows[n_per_category:n_per_category*2]:
        entity = f"[REST] {row['name']}"
        # Query by price bracket / characteristic derived from food type
        ft = row['food_types'][0].lower() if row['food_types'] else "food"
        templates = [
            f"quick {ft} delivery",
            f"tasty {ft} place",
            f"{ft} takeaway",
            f"best {ft}",
        ]
        queries.append({
            'query':         random.choice(templates),
            'target_entity': entity,
            'category':      'attribute_query',
        })

    # ── Category 4: Typo query (OOD typo — names the model has never seen) ──
    for row in good_rows[n_per_category*2:n_per_category*3]:
        entity = f"[REST] {row['name']}"
        words = row['name'].split()
        # Introduce a typo into the longest word
        words_sorted = sorted(words, key=len, reverse=True)
        if len(words_sorted) == 0:
            continue
        main_word = words_sorted[0].lower()
        typo_word = simple_typo(main_word)
        typo_query = row['name'].lower().replace(main_word, typo_word)
        queries.append({
            'query':         typo_query,
            'target_entity': entity,
            'category':      'restaurant_name_typo',
        })

    # ── Category 5: City + cuisine semantic query ──
    city_groups = defaultdict(list)
    for row in good_rows:
        if row['city']:
            city_groups[row['city'].lower()].append(row)

    cities_with_data = [c for c, rows in city_groups.items() if len(rows) >= 2][:n_per_category]
    for city in cities_with_data:
        row = random.choice(city_groups[city])
        entity = f"[REST] {row['name']}"
        ft = row['food_types'][0].lower() if row['food_types'] else "food"
        queries.append({
            'query':         f"{ft} in {city}",
            'target_entity': entity,
            'category':      'city_cuisine_query',
        })

    print(f"  Generated {len(queries)} test queries across 5 categories")
    return queries

# ────────────────────────────────────────────────────────────
# Step 4: Run evaluation
# ────────────────────────────────────────────────────────────
def evaluate_ood(ranker: SwiggyRanker, queries: List[Dict], catalog: List[str]) -> Dict:
    cat_metrics = defaultdict(list)
    wrong_examples = []
    right_examples = []

    for item in queries:
        query  = item['query']
        entity = item['target_entity']
        cat    = item['category']

        if entity not in set(catalog):
            continue  # entity not in index (shouldn't happen)

        results = ranker.rank(query, top_k=10)
        retrieved = [r['entity'] for r in results]

        m = {
            'recall@1':  recall_at_k(retrieved, entity, 1),
            'recall@5':  recall_at_k(retrieved, entity, 5),
            'recall@10': recall_at_k(retrieved, entity, 10),
            'mrr':       mrr(retrieved, entity),
            'ndcg@5':    ndcg_at_k(retrieved, entity, 5),
        }
        cat_metrics[cat].append(m)

        # Collect examples
        top1 = retrieved[0] if retrieved else ""
        ex = {
            'query': query,
            'expected': entity,
            'got_top1': top1,
            'got_top5': retrieved[:5],
            'category': cat,
            'recall@5': m['recall@5'],
        }
        if m['recall@5'] == 1.0:
            right_examples.append(ex)
        else:
            wrong_examples.append(ex)

    return {
        'by_category': {k: agg_metrics(v) for k, v in cat_metrics.items()},
        'overall': agg_metrics([m for v in cat_metrics.values() for m in v]),
        'right_examples': right_examples[:10],
        'wrong_examples': wrong_examples[:10],
    }

# ────────────────────────────────────────────────────────────
# Step 5: Latency benchmark on extended catalog
# ────────────────────────────────────────────────────────────
def benchmark_latency(model, index, n_repeats=200):
    test_queries = ["biryani", "butter chicken", "chiken biryni", "kuch meetha ho jaye", "quick lunch"]
    latencies = []
    n_items = len(index.entities)

    for q in test_queries * (n_repeats // len(test_queries)):
        q_emb = model.encode_texts([q])
        t0 = time.perf_counter()
        _ = index.score(q_emb)
        latencies.append((time.perf_counter() - t0) * 1000)

    arr = sorted(latencies)
    return {
        'n_entities': n_items,
        'n_repeats':  len(arr),
        'mean_ms':    round(sum(arr) / len(arr), 3),
        'p50_ms':     round(arr[len(arr) // 2], 3),
        'p95_ms':     round(arr[int(len(arr) * 0.95)], 3),
        'p99_ms':     round(arr[int(len(arr) * 0.99)], 3),
        'constraint_pass': arr[int(len(arr) * 0.95)] < 100.0,
    }

# ────────────────────────────────────────────────────────────
# Main pipeline
# ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'output'), exist_ok=True)

    print("\n==================================================================")
    print("  SwiggyRanker v1.0 -- Real-World OOD Evaluation")
    print("  Data: Kaggle Swiggy Restaurants Dataset (CC0, 14K downloads)")
    print("==================================================================\n")

    # Load model (trained weights, unchanged)
    print("[1] Loading trained model...")
    model, epoch, metrics = load_checkpoint(
        os.path.join(os.path.dirname(__file__), '..', 'output', 'best_model.pt')
    )
    print(f"    Model epoch={epoch}  train_Recall@5={metrics.get('recall5', 0):.4f}")
    print(f"    Parameters: {model.count_parameters():,}  Size: {model.model_size_mb():.2f}MB")

    # Load real Swiggy data
    print("\n[2] Loading real Swiggy Kaggle data...")
    swiggy_rows = load_swiggy_data(max_restaurants=200)
    print(f"    Unique cuisines found: {len(set(ft for r in swiggy_rows for ft in r['food_types']))}")

    # Build extended catalog
    print("\n[3] Building extended entity index...")
    real_catalog = build_real_catalog(swiggy_rows)
    idx = EmbeddingIndex()
    idx.build(model, real_catalog)
    OOD_INDEX_PATH = os.path.join(os.path.dirname(__file__), '..', 'output', 'ood_entity_index.npz')
    idx.save(OOD_INDEX_PATH)

    # Build ranker on extended catalog
    ranker = SwiggyRanker(model, idx, real_catalog, use_bktree=True, use_bm25=True)

    # Generate real-world queries
    print("\n[4] Generating OOD test queries from real data...")
    queries = generate_real_world_queries(swiggy_rows, n_per_category=20)

    # Category distribution
    cats = defaultdict(int)
    for q in queries: cats[q['category']] += 1
    for cat, n in cats.items():
        print(f"    {cat:<35s} {n} queries")

    # Run evaluation
    print("\n[5] Running OOD evaluation...")
    results = evaluate_ood(ranker, queries, real_catalog)

    # Print results
    print("\n============================================================")
    print("  OOD Evaluation Results (Real Swiggy Data, Never Seen)")
    print("============================================================")

    print("\n  By Query Category:")
    total_queries = 0
    for cat, m in results['by_category'].items():
        n = cats[cat]
        total_queries += n
        print(f"\n  [{cat}]  (n={n})")
        print(f"    Recall@1  = {m.get('recall@1', 0):.4f}")
        print(f"    Recall@5  = {m.get('recall@5', 0):.4f}")
        print(f"    Recall@10 = {m.get('recall@10', 0):.4f}")
        print(f"    MRR       = {m.get('mrr', 0):.4f}")
        print(f"    NDCG@5    = {m.get('ndcg@5', 0):.4f}")

    ov = results['overall']
    print(f"\n  OVERALL (n={total_queries}):")
    print(f"    Recall@1  = {ov.get('recall@1', 0):.4f}")
    print(f"    Recall@5  = {ov.get('recall@5', 0):.4f}")
    print(f"    Recall@10 = {ov.get('recall@10', 0):.4f}")
    print(f"    MRR       = {ov.get('mrr', 0):.4f}")
    print(f"    NDCG@5    = {ov.get('ndcg@5', 0):.4f}")

    # Latency
    print(f"\n[6] Latency benchmark on {len(real_catalog)} entities (200 runs)...")
    lat = benchmark_latency(model, idx, n_repeats=200)
    constraint_ok = "PASS" if lat['constraint_pass'] else "FAIL"
    print(f"    Mean:  {lat['mean_ms']:.3f}ms")
    print(f"    p50:   {lat['p50_ms']:.3f}ms")
    print(f"    p95:   {lat['p95_ms']:.3f}ms  (<100ms: {constraint_ok})")
    print(f"    Items: {lat['n_entities']}")

    # Qualitative examples
    print("\n============================================================")
    print("  Correct Retrievals (Right)")
    print("============================================================")
    for ex in results['right_examples'][:8]:
        print(f"\n  [OK] [{ex['category']}]")
        print(f"       Query:    '{ex['query']}'")
        print(f"       Expected: {ex['expected']}")
        print(f"       Top-1:    {ex['got_top1']}")

    print("\n============================================================")
    print("  Incorrect Retrievals (Wrong)")
    print("============================================================")
    for ex in results['wrong_examples'][:8]:
        top5_short = [e.replace('[REST] ', '').replace('[DISH] ', '') for e in ex['got_top5']]
        print(f"\n  [MISS] [{ex['category']}]")
        print(f"         Query:    '{ex['query']}'")
        print(f"         Expected: {ex['expected']}")
        print(f"         Top-5:    {top5_short}")

    print("\n============================================================")
    print("  BK-Tree Analysis on Real OOD Names")
    print("============================================================")
    tn = ranker.typo_normalizer
    typo_tests = [
        "tandor hut",         # Tandoor Hut
        "tunday kabyabi",     # Tunday Kababi
        "kim le",             # Kim Lee
        "new punjabi hotel",  # New Punjabi Hotel
        "buter chiken",       # Butter Chicken
        "chiken biryni",      # Chicken Biryani
    ]
    for q in typo_tests:
        norm = tn.normalize(q)
        changed = " [corrected]" if norm != q else " [no change]"
        print(f"  '{q}' -> '{norm}'{changed}")

    # Save full results
    out_data = {
        'evaluation': results['by_category'],
        'overall': results['overall'],
        'latency': lat,
        'n_queries': total_queries,
        'catalog_size': len(real_catalog),
        'model_epoch': epoch,
    }
    out_path = os.path.join(os.path.dirname(__file__), '..', 'output', 'ood_eval_results.json')
    with open(out_path, 'w') as f:
        # Only save serializable parts
        json.dump({
            'evaluation': {k: {mk: float(mv) for mk, mv in m.items()} for k, m in out_data['evaluation'].items()},
            'overall': {k: float(v) for k, v in out_data['overall'].items()},
            'latency': out_data['latency'],
            'n_queries': out_data['n_queries'],
            'catalog_size': out_data['catalog_size'],
            'model_epoch': out_data['model_epoch'],
        }, f, indent=2)
    print(f"\n  Full results saved to: output/ood_eval_results.json")
    print("\n==================================================================\n")
