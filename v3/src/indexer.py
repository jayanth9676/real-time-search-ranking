"""
src/indexer.py - Embedding Index for SwiggyRanker v1.0

Implements the asymmetric compute pattern central to bi-encoder inference:

OFFLINE (once):
    Build and persist document embeddings for the entire entity catalog.
    EmbeddingIndex.build(model, entities) → saves .npz

ONLINE (per query, <1ms):
    Load index → score query_emb @ index_emb.T → top-k

The index is stored as a compressed NumPy array (.npz).
For 150 entities × 128 dims × float32 = 75KB — tiny.
Scales to 100K entities at 50MB — still feasible.

INT8 quantization:
    torch.quantization.quantize_dynamic on Linear/EmbeddingBag layers
    achieves ~4× size reduction with <0.5% recall drop.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Optional

from .model import DualStreamBiEncoder


class EmbeddingIndex:
    """
    Persisted document embedding index.

    Usage:
        # Build (after training)
        idx = EmbeddingIndex()
        idx.build(model, entity_catalog)
        idx.save("output/entity_index.npz")

        # Query (at inference)
        idx = EmbeddingIndex.load("output/entity_index.npz")
        scores = idx.score(query_emb)   # (M,)
        top5 = idx.top_k(query_emb, 5)  # List[(score, entity)]
    """

    def __init__(self):
        self.embeddings: Optional[np.ndarray] = None   # (M, D) float32
        self.entities:   Optional[List[str]]  = None   # M Strings
        self._emb_tensor: Optional[torch.Tensor] = None  # for GPU scoring

    # ── Build ──

    def build(
        self,
        model: DualStreamBiEncoder,
        entities: List[str],
        batch_size: int = 64,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """Encode all entities and populate the index."""
        model.eval()
        model.to(device)
        all_embs = []
        with torch.no_grad():
            for start in range(0, len(entities), batch_size):
                chunk = entities[start : start + batch_size]
                emb = model.encode_texts(chunk)   # (B, D)
                all_embs.append(emb.cpu().numpy())

        self.embeddings = np.vstack(all_embs).astype(np.float32)  # (M, D)
        self.entities   = list(entities)
        self._emb_tensor = torch.from_numpy(self.embeddings)
        print(f"  Index built: {len(entities)} entities × {self.embeddings.shape[1]}-dim")

    # ── Persist ──

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            entities=np.array(self.entities, dtype=object),
        )
        size_kb = os.path.getsize(path + ".npz" if not path.endswith(".npz") else path) / 1024
        print(f"  Index saved to {path}  ({size_kb:.1f} KB)")

    @classmethod
    def load(cls, path: str) -> "EmbeddingIndex":
        if not path.endswith(".npz"):
            path = path + ".npz"
        data = np.load(path, allow_pickle=True)
        idx = cls()
        idx.embeddings  = data["embeddings"].astype(np.float32)
        idx.entities    = data["entities"].tolist()
        idx._emb_tensor = torch.from_numpy(idx.embeddings)
        return idx

    # ── Query ──

    def score(self, query_emb: torch.Tensor) -> np.ndarray:
        """
        Score all entities against a single query embedding.

        Args:
            query_emb: (1, D) or (D,) normalized tensor

        Returns: (M,) numpy float32 cosine similarities
        """
        if query_emb.dim() == 1:
            query_emb = query_emb.unsqueeze(0)
        scores = torch.mm(query_emb.cpu().detach(), self._emb_tensor.t())  # (1, M)
        return scores.squeeze(0).detach().numpy()

    def score_batch(self, query_embs: torch.Tensor) -> np.ndarray:
        """
        Score all entities against a batch of query embeddings.

        Args:
            query_embs: (B, D) normalized tensor

        Returns: (B, M) numpy float32
        """
        scores = torch.mm(query_embs.cpu().detach(), self._emb_tensor.t())  # (B, M)
        return scores.detach().numpy()

    def top_k(
        self,
        query_emb: torch.Tensor,
        k: int = 5,
    ) -> List[Tuple[float, str]]:
        """
        Return top-k (score, entity) pairs for a single query.
        """
        scores = self.score(query_emb)  # (M,)
        top_indices = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.entities[i]) for i in top_indices]

    def top_k_batch(
        self,
        query_embs: torch.Tensor,
        k: int = 5,
    ) -> List[List[Tuple[float, str]]]:
        """
        Return top-k (score, entity) for each query in a batch.
        """
        scores = self.score_batch(query_embs)  # (B, M)
        results = []
        for row in scores:
            top_indices = np.argsort(-row)[:k]
            results.append([(float(row[i]), self.entities[i]) for i in top_indices])
        return results


def quantize_model(model: DualStreamBiEncoder) -> DualStreamBiEncoder:
    """
    Apply INT8 dynamic quantization to Linear and EmbeddingBag layers.
    Reduces model size ~4× with minimal accuracy impact.
    """
    return torch.quantization.quantize_dynamic(
        model,
        {nn.Linear, nn.EmbeddingBag},
        dtype=torch.qint8,
    )
