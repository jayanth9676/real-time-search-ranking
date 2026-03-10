"""
src/evaluate.py - Comprehensive evaluation suite for SwiggyRanker v1.0

Metrics:
  - Recall@1, Recall@5, Recall@10
  - MRR (Mean Reciprocal Rank)
  - NDCG@5 (Normalized Discounted Cumulative Gain)
  - Per-category breakdown (exact, typo, cuisine, dietary, Hinglish, occasion, attribute, vague)
  - Latency benchmark: 500-item score in ms (100-run mean + p95)

All metrics reported per task (A=restaurant, B=dish, C=typo) and combined.
"""

import time
import json
import math
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

from .model   import DualStreamBiEncoder
from .ranker  import SwiggyRanker
from .indexer import EmbeddingIndex
from .data    import DataGenerator, ENTITY_CATALOG


# ──────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ──────────────────────────────────────────────────────────────────────────────

def recall_at_k(retrieved: List[str], relevant: str, k: int) -> float:
    return float(relevant in retrieved[:k])


def reciprocal_rank(retrieved: List[str], relevant: str) -> float:
    for i, e in enumerate(retrieved):
        if e == relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: str, k: int) -> float:
    dcg = 0.0
    for i, e in enumerate(retrieved[:k]):
        if e == relevant:
            dcg += 1.0 / math.log2(i + 2)
    # IDCG for a single relevant document: 1/log2(2) = 1.0
    return dcg  # normalized against ideal DCG=1.0


# ──────────────────────────────────────────────────────────────────────────────
# Evaluator
# ──────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """
    Full evaluation suite for SwiggyRanker.

    Evaluates on the seed pairs (and/or provided test pairs)
    across all assignment tasks:
      Task A — Restaurant matching
      Task B — Dish matching
      Task C — Typo tolerance
    """

    def __init__(
        self,
        ranker:     SwiggyRanker,
        entities:   List[str],
        seed_path:  str = "data.json",
    ):
        self.ranker   = ranker
        self.entities = entities

        with open(seed_path, "r", encoding="utf-8") as f:
            self.seed_pairs = json.load(f)

    def _get_retrieved(self, query: str, top_k: int = 10) -> List[str]:
        results = self.ranker.rank(query, top_k=top_k)
        return [r["entity"] for r in results]

    # ── Single query evaluation ──

    def evaluate_pair(
        self,
        query:  str,
        entity: str,
        top_k:  int = 10,
    ) -> Dict[str, float]:
        retrieved = self._get_retrieved(query, top_k)
        return {
            "recall@1":  recall_at_k(retrieved, entity, 1),
            "recall@5":  recall_at_k(retrieved, entity, 5),
            "recall@10": recall_at_k(retrieved, entity, 10),
            "mrr":       reciprocal_rank(retrieved, entity),
            "ndcg@5":    ndcg_at_k(retrieved, entity, 5),
        }

    # ── Full evaluation on seed pairs ──

    def evaluate_all(self, verbose: bool = True) -> Dict[str, Any]:
        categories: Dict[str, List[Dict]] = defaultdict(list)
        tasks: Dict[str, List[Dict]] = {"A": [], "B": [], "C": [], "all": []}

        for item in self.seed_pairs:
            query    = item["query"]
            entity   = item.get("target_entity", "")
            category = item.get("category", "unknown")
            if not entity or entity not in set(self.entities):
                continue

            metrics = self.evaluate_pair(query, entity)
            categories[category].append(metrics)
            tasks["all"].append(metrics)

            # Classify task
            if entity.startswith("[REST]"):
                tasks["A"].append(metrics)
                tasks["B"].append(metrics)  # All entities also tested for dish
            elif entity.startswith("[DISH]"):
                tasks["B"].append(metrics)
            if category == "misspelled dish names":
                tasks["C"].append(metrics)

        # Aggregate
        def agg(mlist: List[Dict]) -> Dict:
            if not mlist:
                return {}
            keys = mlist[0].keys()
            return {k: round(sum(m[k] for m in mlist) / len(mlist), 4)
                    for k in keys}

        results = {
            "tasks": {
                "A (Restaurant Matching)": agg(tasks["A"]),
                "B (Dish Matching)":       agg(tasks["B"]),
                "C (Typo Tolerance)":      agg(tasks["C"]),
                "Overall":                 agg(tasks["all"]),
            },
            "by_category": {k: agg(v) for k, v in categories.items()},
            "n_pairs": len(self.seed_pairs),
        }

        if verbose:
            self._print_results(results)
        return results

    # ── Task-specific evaluation tables ──

    def evaluate_task_a(self, n_restaurants: int = 10) -> Dict:
        """Task A: Query-Restaurant Matcher — sample n restaurants, test all seed queries."""
        rest_entities = [e for e in self.entities if e.startswith("[REST]")][:n_restaurants]
        queries = [s for s in self.seed_pairs
                   if s.get("target_entity", "").startswith("[REST]")]

        results = {}
        for item in queries:
            q   = item["query"]
            ent = item["target_entity"]
            if ent not in set(rest_entities):
                continue
            retrieved = [r["entity"] for r in self.ranker.rank(q, top_k=5, task="restaurant")]
            results[q] = {
                "expected": ent,
                "got":      retrieved[:5],
                "recall@5": recall_at_k(retrieved, ent, 5),
                "mrr":      reciprocal_rank(retrieved, ent),
            }
        return results

    def evaluate_task_c(self) -> Dict:
        """Task C: Typo-tolerant queries — specifically the misspelled category."""
        typo_pairs = [s for s in self.seed_pairs
                      if s.get("category") == "misspelled dish names"]
        results = {}
        for item in typo_pairs:
            q   = item["query"]
            ent = item["target_entity"]
            retrieved = [r["entity"] for r in self.ranker.rank(q, top_k=5)]
            results[q] = {
                "expected": ent,
                "got":      retrieved[:5],
                "recall@5": recall_at_k(retrieved, ent, 5),
                "mrr":      reciprocal_rank(retrieved, ent),
            }
        return results

    # ── Latency benchmark ──

    def benchmark_latency(
        self,
        n_items:   int = 500,
        n_repeats: int = 100,
        batch_queries: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Benchmark inference latency: how long to score n_items in one call.
        Uses a fixed test query, repeated n_repeats times.

        Returns mean_ms, p50_ms, p95_ms.
        """
        test_query = "butter chicken"
        target_entities = self.entities[:n_items]

        # Build a temporary index with n_items entities
        from .indexer import EmbeddingIndex
        temp_model = self.ranker.model
        temp_index = EmbeddingIndex()
        # Reuse existing index if large enough
        if len(self.ranker.index.entities) >= n_items:
            temp_index = self.ranker.index
        else:
            temp_index.build(temp_model, target_entities)

        latencies = []
        q_emb = temp_model.encode_texts([test_query])  # warm-up encode

        for _ in range(n_repeats):
            t0 = time.perf_counter()
            _ = temp_index.score(q_emb)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)

        arr = sorted(latencies)
        return {
            "n_items":   n_items,
            "n_repeats": n_repeats,
            "mean_ms":   round(sum(arr) / len(arr), 3),
            "p50_ms":    round(arr[len(arr) // 2], 3),
            "p95_ms":    round(arr[int(len(arr) * 0.95)], 3),
            "p99_ms":    round(arr[int(len(arr) * 0.99)], 3),
            "min_ms":    round(arr[0], 3),
            "max_ms":    round(arr[-1], 3),
            "constraint_pass": arr[int(len(arr) * 0.95)] < 100.0,
        }

    # ── Pretty printer ──

    def _print_results(self, results: Dict) -> None:
        sep = "=" * 68
        print("\n" + sep)
        print("SwiggyRanker v1.0 -- Evaluation Results")
        print(sep)

        for task_name, metrics in results["tasks"].items():
            if not metrics:
                continue
            print(f"\n  {task_name}:")
            print(f"    Recall@1  = {metrics.get('recall@1',0):.4f}")
            print(f"    Recall@5  = {metrics.get('recall@5',0):.4f}")
            print(f"    Recall@10 = {metrics.get('recall@10',0):.4f}")
            print(f"    MRR       = {metrics.get('mrr',0):.4f}")
            print(f"    NDCG@5    = {metrics.get('ndcg@5',0):.4f}")

        print(f"\n  By Category:")
        for cat, metrics in results["by_category"].items():
            r5  = metrics.get("recall@5", 0)
            mrr = metrics.get("mrr", 0)
            print(f"    {cat:<35s}  Recall@5={r5:.3f}  MRR={mrr:.3f}")

        print(sep + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Qualitative Demo
# ──────────────────────────────────────────────────────────────────────────────

def run_qualitative_demo(ranker: SwiggyRanker) -> None:
    """
    Run 5 qualitative examples demonstrating all task capabilities.
    Required by assignment deliverables.
    """
    examples = [
        # Task A: Restaurant matching
        ("butter chicken near me",        "restaurant",  "Task A - Restaurant Query"),
        # Task B: Dish matching
        ("healthy salad lunch",           "dish",        "Task B - Dish Query"),
        # Task C: Typo tolerance
        ("chiken biryni",                 "dish",        "Task C - Typo Tolerance"),
        # Hinglish
        ("kuch meetha ho jaye",           "all",         "Hinglish Query"),
        # Semantic / Vague
        ("something for a rainy evening", "all",         "Vague / Exploratory Query"),
    ]

    sep = "=" * 68
    print("\n" + sep)
    print("SwiggyRanker v1.0 -- 5 Qualitative Examples")
    print(sep)

    for query, task, label in examples:
        results = ranker.rank(query, top_k=5, task=task)
        print(f"\n[{label}]")
        print(f"  Query: '{query}'")
        if results and results[0].get("normalized_query", query) != query:
            print(f"  Normalized: '{results[0]['normalized_query']}'")
        print("  Top-5 Results:")
        for r in results:
            bar_len = min(20, max(0, int(r["score"] * 20)))
            bar = "#" * bar_len + "-" * (20 - bar_len)
            print(f"    {r['rank']}. [{bar}] {r['score']:.4f}  {r['entity']}")

    print(sep + "\n")

