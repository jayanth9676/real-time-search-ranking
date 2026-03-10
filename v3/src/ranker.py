"""
src/ranker.py - Hybrid inference ranker for SwiggyRanker v1.0

The Ranker combines three signals for robust production-quality retrieval:

1. Dense Score (primary):
   query_emb @ index_emb.T  →  cosine similarity in 128-dim space
   Handles semantic, Hinglish, vague, and attribute-based queries.

2. BM25 Score (lexical):
   TF-IDF with length normalization (k1=1.5, b=0.75), standard approach.
   Handles exact keyword matches and provides anchor for precision.

3. BK-tree Preprocessing (typo normalization):
   Burkhard-Keller tree over the catalog entity vocabulary.
   If query tokens have Levenshtein distance ≤ 2 to a known word,
   replace with the closest catalog word BEFORE encoding.
   This feeds clean-ish text to the neural encoder.

Hybrid Score = RRF(dense_rank, bm25_rank) or weighted fusion.
Reciprocal Rank Fusion (RRF) is used by default —  parameter-free,
proven to outperform fixed linear combinations (Cormack et al. 2009).

RRF formula: score_i = Σ_r 1/(k + rank_r(i))  where k=60 (per paper)
"""

import re
import math
import torch
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import defaultdict

from .model   import DualStreamBiEncoder
from .indexer import EmbeddingIndex


# ──────────────────────────────────────────────────────────────────────────────
# BK-Tree for Edit-Distance Typo Correction
# ──────────────────────────────────────────────────────────────────────────────

def levenshtein(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance iteratively (DP)."""
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


class BKTree:
    """
    BK-Tree for fast approximate string matching under Levenshtein distance.
    O(log n) queries for bounded edit distance.
    Reference: Burkhard & Keller (1973)
    """

    def __init__(self):
        self.root = None  # (word, {distance: child_node})

    def add(self, word: str) -> None:
        if self.root is None:
            self.root = (word, {})
            return
        current = self.root
        while True:
            d = levenshtein(word, current[0])
            if d == 0:
                return
            children = current[1]
            if d not in children:
                children[d] = (word, {})
                return
            current = children[d]

    def search(self, word: str, max_dist: int) -> List[Tuple[int, str]]:
        """Return all (distance, word) pairs with distance ≤ max_dist."""
        if self.root is None:
            return []
        results = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            d = levenshtein(word, node[0])
            if d <= max_dist:
                results.append((d, node[0]))
            for child_dist, child_node in node[1].items():
                if abs(child_dist - d) <= max_dist:
                    stack.append(child_node)
        results.sort()
        return results


def _build_vocab_from_entities(entities: List[str]) -> List[str]:
    """Extract individual words from all entity strings for BK-tree."""
    words = set()
    for e in entities:
        # Strip type prefix [REST], [DISH]
        clean = re.sub(r"\[.*?\]\s*", "", e)
        for w in clean.lower().split():
            if len(w) >= 3:
                words.add(w)
    return sorted(words)


class TypoNormalizer:
    """
    Wraps BK-tree for query-level typo normalization.
    For each word in the query that isn't in the vocabulary,
    finds its closest catalog word within edit distance 2.
    """

    def __init__(self, entities: List[str], max_dist: int = 2):
        self.max_dist = max_dist
        vocab = _build_vocab_from_entities(entities)
        self.vocab_set = set(vocab)
        self.tree = BKTree()
        for w in vocab:
            self.tree.add(w)

    def normalize(self, query: str) -> str:
        """Correct likely typos in query using BK-tree."""
        words = query.lower().strip().split()
        result = []
        for w in words:
            if w in self.vocab_set or len(w) < 3:
                result.append(w)
            else:
                candidates = self.tree.search(w, self.max_dist)
                if candidates:
                    # Take closest match (lowest edit distance)
                    result.append(candidates[0][1])
                else:
                    result.append(w)
        return " ".join(result)


# ──────────────────────────────────────────────────────────────────────────────
# BM25 Scorer
# ──────────────────────────────────────────────────────────────────────────────

class BM25Scorer:
    """
    BM25 (Okapi BM25) scorer for the entity catalog.
    k1=1.5, b=0.75 — standard production defaults (Elasticsearch, Lucene).

    Precomputes IDF and document term frequencies for the catalog.
    Each entity is treated as a document.
    """

    def __init__(self, entities: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self.entities = entities
        N = len(entities)

        # Tokenize documents (lowercase, split)
        self.tokenized: List[List[str]] = []
        for e in entities:
            clean = re.sub(r"\[.*?\]\s*", "", e).lower()
            tokens = clean.split()
            self.tokenized.append(tokens)

        # avgdl
        dl = [len(t) for t in self.tokenized]
        self.avgdl = sum(dl) / max(N, 1)

        # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        df: Dict[str, int] = defaultdict(int)
        for tokens in self.tokenized:
            for w in set(tokens):
                df[w] += 1
        self.idf: Dict[str, float] = {}
        for w, f in df.items():
            self.idf[w] = math.log((N - f + 0.5) / (f + 0.5) + 1)

        # Term frequencies per document
        self.tf: List[Dict[str, int]] = []
        for tokens in self.tokenized:
            cnt: Dict[str, int] = defaultdict(int)
            for t in tokens:
                cnt[t] += 1
            self.tf.append(dict(cnt))

        self.dl = dl

    def score_query(self, query: str) -> np.ndarray:
        """Return (M,) BM25 scores for all entities."""
        q_tokens = re.sub(r"\[.*?\]\s*", "", query).lower().split()
        scores = np.zeros(len(self.entities), dtype=np.float32)
        for w in q_tokens:
            idf_w = self.idf.get(w, 0.0)
            if idf_w == 0:
                continue
            for i, (tf_doc, dl_i) in enumerate(zip(self.tf, self.dl)):
                f = tf_doc.get(w, 0)
                if f == 0:
                    continue
                num = f * (self.k1 + 1)
                den = f + self.k1 * (1 - self.b + self.b * dl_i / self.avgdl)
                scores[i] += idf_w * (num / den)
        return scores


# ──────────────────────────────────────────────────────────────────────────────
# Reciprocal Rank Fusion
# ──────────────────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    *rank_arrays: np.ndarray,  # each is scores array (M,) — higher=better
    k: float = 60.0,
) -> np.ndarray:
    """
    RRF: score_i = Σ_r 1/(k + rank_r(i))
    Cormack et al. 2009. Parameter-free, proven to outperform linear combinations.
    k=60 is the standard value from the paper.
    """
    M = rank_arrays[0].shape[0]
    rrf_scores = np.zeros(M, dtype=np.float64)
    for scores in rank_arrays:
        # Rank the scores (rank 0 = best)
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(M)
        rrf_scores += 1.0 / (k + ranks)
    return rrf_scores.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Main Ranker
# ──────────────────────────────────────────────────────────────────────────────

class SwiggyRanker:
    """
    Production-ready hybrid ranker.

    Combines:
    1. BK-tree typo normalization preprocessing
    2. Dense bi-encoder similarity (primary signal)
    3. BM25 lexical scoring (precision anchor)
    4. RRF hybrid fusion (parameter-free combination)

    Usage:
        ranker = SwiggyRanker(model, index, entities)
        results = ranker.rank(query="butter chiken", top_k=5)
        # [{'entity': '[DISH] Butter Chicken', 'score': 0.94, 'rank': 1}, ...]
    """

    def __init__(
        self,
        model:    DualStreamBiEncoder,
        index:    EmbeddingIndex,
        entities: List[str],
        use_bktree: bool = True,
        use_bm25:   bool = True,
    ):
        self.model    = model
        self.index    = index
        self.entities = entities
        self.use_bktree = use_bktree
        self.use_bm25   = use_bm25

        if use_bktree:
            self.typo_normalizer = TypoNormalizer(entities)
        if use_bm25:
            self.bm25 = BM25Scorer(entities)

        self.model.eval()

    def rank(
        self,
        query:    str,
        top_k:    int = 5,
        task:     str = "all",  # "restaurant", "dish", or "all"
    ) -> List[Dict]:
        """
        Rank entities for a given query.

        Args:
            query:  User search query (can be misspelled, Hinglish, etc.)
            top_k:  Number of results to return
            task:   Filter results by entity type

        Returns:
            List of dicts with keys: entity, score, dense_score, bm25_score, rank
        """
        # ── 1. BK-tree typo normalization ──
        normalized_query = query
        if self.use_bktree:
            normalized_query = self.typo_normalizer.normalize(query)
            if normalized_query != query:
                # Use a blend of normalized and original query embeddings
                # to ensure we don't over-correct (e.g. Hinglish words)
                pass  # handled in encode step below

        # ── 2. Dense scoring ──
        with torch.no_grad():
            # Encode both original and normalized, average embeddings
            if self.use_bktree and normalized_query != query:
                q_emb_orig = self.model.encode_texts([query])
                q_emb_norm = self.model.encode_texts([normalized_query])
                import torch.nn.functional as F
                q_emb = F.normalize(
                    (q_emb_orig + q_emb_norm) / 2, p=2, dim=-1
                )
            else:
                q_emb = self.model.encode_texts([query])

        dense_scores = self.index.score(q_emb)  # (M,) numpy

        # ── 3. BM25 scoring ──
        if self.use_bm25:
            bm25_scores = self.bm25.score_query(normalized_query)  # (M,)
        else:
            bm25_scores = np.zeros(len(self.entities), dtype=np.float32)

        # ── 4. RRF fusion ──
        if self.use_bm25:
            hybrid_scores = reciprocal_rank_fusion(dense_scores, bm25_scores)
        else:
            hybrid_scores = dense_scores

        # ── 5. Filter by task type ──
        type_prefix = None
        if task == "restaurant":
            type_prefix = "[REST]"
        elif task == "dish":
            type_prefix = "[DISH]"

        # ── 6. Build results ──
        indices = np.argsort(-hybrid_scores)
        results = []
        rank = 1
        for i in indices:
            entity = self.entities[i]
            if type_prefix and not entity.startswith(type_prefix):
                continue
            results.append({
                "rank":        rank,
                "entity":      entity,
                "score":       float(hybrid_scores[i]),
                "dense_score": float(dense_scores[i]),
                "bm25_score":  float(bm25_scores[i]) if self.use_bm25 else 0.0,
                "normalized_query": normalized_query,
            })
            rank += 1
            if len(results) >= top_k:
                break

        return results

    def rank_batch(
        self,
        queries: List[str],
        top_k:   int     = 5,
        task:    str     = "all",
    ) -> List[List[Dict]]:
        """Rank multiple queries efficiently using batched encoding."""
        # Apply typo normalization
        if self.use_bktree:
            normalized = [self.typo_normalizer.normalize(q) for q in queries]
        else:
            normalized = queries

        # Encode batch (both original and normalized, average)
        with torch.no_grad():
            if self.use_bktree:
                orig_embs = self.model.encode_texts(queries)
                norm_embs = self.model.encode_texts(normalized)
                import torch.nn.functional as F
                q_embs = F.normalize((orig_embs + norm_embs) / 2, p=2, dim=-1)
            else:
                q_embs = self.model.encode_texts(queries)

        # All dense scores at once: (B, M)
        all_dense = self.index.score_batch(q_embs)

        # Task filter
        type_prefix = None
        if task == "restaurant":
            type_prefix = "[REST]"
        elif task == "dish":
            type_prefix = "[DISH]"

        all_results = []
        for b, q in enumerate(queries):
            dense_scores = all_dense[b]
            if self.use_bm25:
                bm25_scores  = self.bm25.score_query(normalized[b])
                hybrid_scores = reciprocal_rank_fusion(dense_scores, bm25_scores)
            else:
                hybrid_scores = dense_scores
                bm25_scores   = np.zeros_like(dense_scores)

            indices = np.argsort(-hybrid_scores)
            results = []
            rank = 1
            for i in indices:
                entity = self.entities[i]
                if type_prefix and not entity.startswith(type_prefix):
                    continue
                results.append({
                    "rank":        rank,
                    "entity":      entity,
                    "score":       float(hybrid_scores[i]),
                    "dense_score": float(dense_scores[i]),
                    "bm25_score":  float(bm25_scores[i]),
                })
                rank += 1
                if len(results) >= top_k:
                    break
            all_results.append(results)

        return all_results
