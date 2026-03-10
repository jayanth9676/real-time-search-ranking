import math
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict
import re


class BM25:
    """
    BM25 ranking function for text retrieval.
    
    Okapi BM25 formula:
    score(Q, D) = sum_{q in Q} IDF(q) * (f(q, D) * (k1 + 1)) / 
                                   (f(q, D) + k1 * (1 - b + b * |D| / avgdl))
    
    Parameters:
    - k1: term frequency saturation (typically 1.2-2.0)
    - b: document length normalization (typically 0.75)
    """
    
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        min_document_freq: int = 1
    ):
        self.k1 = k1
        self.b = b
        self.min_document_freq = min_document_freq
        
        self.documents: List[str] = []
        self.tokenized_docs: List[List[str]] = []
        self.doc_lengths: List[int] = []
        self.avgdl: float = 0.0
        
        self.doc_freq: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.num_docs: int = 0
        
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization - lowercase and split on non-alphanumeric."""
        text = text.lower()
        tokens = re.findall(r'\w+', text)
        return tokens
        
    def fit(self, documents: List[str]) -> 'BM25':
        """
        Build BM25 index from documents.
        
        Args:
            documents: List of document strings
        """
        self.documents = documents
        self.num_docs = len(documents)
        
        self.tokenized_docs = [self._tokenize(doc) for doc in documents]
        self.doc_lengths = [len(doc) for doc in self.tokenized_docs]
        self.avgdl = sum(self.doc_lengths) / self.num_docs if self.num_docs > 0 else 0
        
        df_counter = Counter()
        for doc_tokens in self.tokenized_docs:
            unique_tokens = set(doc_tokens)
            for token in unique_tokens:
                df_counter[token] += 1
        
        self.doc_freq = {term: freq for term, freq in df_counter.items() 
                        if freq >= self.min_document_freq}
        
        for term, df in self.doc_freq.items():
            self.idf[term] = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1)
            
        return self
        
    def score(self, query: str, doc_idx: int) -> float:
        """Score a single query against a single document."""
        query_tokens = self._tokenize(query)
        doc_tokens = self.tokenized_docs[doc_idx]
        doc_length = self.doc_lengths[doc_idx]
        
        score = 0.0
        doc_tf = Counter(doc_tokens)
        
        for q_term in query_tokens:
            if q_term not in self.idf:
                continue
                
            tf = doc_tf.get(q_term, 0)
            idf = self.idf[q_term]
            
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / self.avgdl)
            
            score += idf * numerator / denominator
            
        return score
        
    def score_batch(self, query: str) -> np.ndarray:
        """Score a query against all documents."""
        scores = np.zeros(self.num_docs)
        
        for i in range(self.num_docs):
            scores[i] = self.score(query, i)
            
        return scores
        
    def get_top_k(
        self,
        query: str,
        k: int = 10,
        exclude_indices: Optional[List[int]] = None
    ) -> List[Tuple[int, float]]:
        """
        Get top-k documents for a query.
        
        Args:
            query: Search query
            k: Number of results
            exclude_indices: Indices to exclude (e.g., positive documents)
            
        Returns:
            List of (doc_index, score) tuples
        """
        scores = self.score_batch(query)
        
        if exclude_indices is not None:
            for idx in exclude_indices:
                if 0 <= idx < len(scores):
                    scores[idx] = -float('inf')
        
        top_indices = np.argsort(scores)[::-1][:k]
        
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]
    
    def get_hard_negatives(
        self,
        query: str,
        positive_idx: int,
        num_negatives: int = 5
    ) -> List[int]:
        """
        Get hard negative indices for a query.
        Hard negatives are documents that rank high in BM25 but are not the positive.
        
        Args:
            query: Query string
            positive_idx: Index of the positive document
            num_negatives: Number of hard negatives to return
            
        Returns:
            List of negative document indices
        """
        top_docs = self.get_top_k(
            query, 
            k=num_negatives + 10,
            exclude_indices=[positive_idx]
        )
        
        return [idx for idx, score in top_docs[:num_negatives]]


class HybridRetriever:
    """
    Hybrid retrieval combining BM25 and dense neural retrieval.
    
    Uses Reciprocal Rank Fusion (RRF) to combine rankings:
    RRF(d) = sum_{r in retrievers} 1 / (k + rank_r(d))
    
    Standard parameters: k=60, p=1
    """
    
    def __init__(
        self,
        bm25: Optional[BM25] = None,
        dense_encoder: Optional[object] = None,
        processor: Optional[object] = None,
        rrf_k: float = 60.0,
        rrf_p: float = 1.0,
        dense_weight: float = 0.5,
        use_rrf: bool = True
    ):
        self.bm25 = bm25
        self.dense_encoder = dense_encoder
        self.processor = processor
        self.rrf_k = rrf_k
        self.rrf_p = rrf_p
        self.dense_weight = dense_weight
        self.use_rrf = use_rrf
        
    def search_bm25(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        """BM25-only search."""
        if self.bm25 is None:
            return []
        return self.bm25.get_top_k(query, k=top_k)
    
    def search_dense(
        self, 
        query: str, 
        document_embeddings: np.ndarray,
        top_k: int = 100
    ) -> List[Tuple[int, float]]:
        """Dense neural search."""
        if self.dense_encoder is None or self.processor is None:
            return []
            
        trigram_ids, char_ids = self.processor.process_batch([query])
        
        import torch
        trigram_tensor = torch.tensor(trigram_ids, dtype=torch.long)
        char_tensor = torch.tensor(char_ids, dtype=torch.long)
        
        with torch.no_grad():
            query_emb = self.dense_encoder.encode(trigram_tensor, char_tensor)
            query_emb = query_emb.cpu().numpy()[0]
        
        scores = np.dot(document_embeddings, query_emb)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        return [(int(idx), float(scores[idx])) for idx in top_indices]
    
    def search_hybrid(
        self,
        query: str,
        document_embeddings: np.ndarray,
        top_k: int = 10,
        bm25_weight: float = 0.4
    ) -> List[Tuple[int, float]]:
        """
        Hybrid search combining BM25 and dense retrieval.
        
        Args:
            query: Search query
            document_embeddings: Pre-computed document embeddings
            top_k: Number of results to return
            bm25_weight: Weight for BM25 scores (dense_weight = 1 - bm25_weight)
            
        Returns:
            List of (doc_index, combined_score) tuples
        """
        if not self.use_rrf:
            return self._weighted_hybrid(query, document_embeddings, top_k, bm25_weight)
        
        bm25_results = self.search_bm25(query, top_k=top_k * 2)
        
        dense_results = self.search_dense(query, document_embeddings, top_k=top_k * 2)
        
        bm25_ranks = {idx: rank + 1 for rank, (idx, _) in enumerate(bm25_results)}
        dense_ranks = {idx: rank + 1 for rank, (idx, _) in enumerate(dense_results)}
        
        all_doc_indices = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        
        rrf_scores = {}
        for doc_idx in all_doc_indices:
            rrf = 0.0
            
            if doc_idx in bm25_ranks:
                rrf += 1.0 / (self.rrf_k + bm25_ranks[doc_idx])
            
            if doc_idx in dense_ranks:
                rrf += 1.0 / (self.rrf_k + dense_ranks[doc_idx])
            
            rrf_scores[doc_idx] = rrf
        
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_results[:top_k]
    
    def _weighted_hybrid(
        self,
        query: str,
        document_embeddings: np.ndarray,
        top_k: int,
        bm25_weight: float
    ) -> List[Tuple[int, float]]:
        """Weighted score combination."""
        bm25_scores = self.bm25.score_batch(query) if self.bm25 else np.zeros(len(document_embeddings))
        
        dense_scores = self._get_dense_scores(query, document_embeddings)
        
        bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)
        dense_norm = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min() + 1e-8)
        
        combined = bm25_weight * bm25_norm + (1 - bm25_weight) * dense_norm
        
        top_indices = np.argsort(combined)[::-1][:top_k]
        
        return [(int(idx), float(combined[idx])) for idx in top_indices]
    
    def _get_dense_scores(self, query: str, document_embeddings: np.ndarray) -> np.ndarray:
        """Get dense scores for a query."""
        if self.dense_encoder is None or self.processor is None:
            return np.zeros(len(document_embeddings))
            
        trigram_ids, char_ids = self.processor.process_batch([query])
        
        import torch
        trigram_tensor = torch.tensor(trigram_ids, dtype=torch.long)
        char_tensor = torch.tensor(char_ids, dtype=torch.long)
        
        with torch.no_grad():
            query_emb = self.dense_encoder.encode(trigram_tensor, char_tensor)
            query_emb = query_emb.cpu().numpy()[0]
        
        return np.dot(document_embeddings, query_emb)


class HardNegativeMiner:
    """
    Mines hard negatives using BM25 for training.
    
    For each query-positive pair:
    1. Use BM25 to find top documents
    2. Exclude the positive document
    3. Return top-k BM25 hits as hard negatives
    """
    
    def __init__(
        self,
        documents: List[str],
        k1: float = 1.5,
        b: float = 0.75,
        num_negatives: int = 5
    ):
        self.bm25 = BM25(k1=k1, b=b)
        self.bm25.fit(documents)
        self.documents = documents
        self.num_negatives = num_negatives
        
    def mine(
        self,
        queries: List[str],
        positive_indices: List[int]
    ) -> List[List[int]]:
        """
        Mine hard negatives for a batch of queries.
        
        Args:
            queries: List of query strings
            positive_indices: List of positive document indices
            
        Returns:
            List of lists of negative indices
        """
        negatives = []
        
        for query, pos_idx in zip(queries, positive_indices):
            hard_neg = self.bm25.get_hard_negatives(
                query, 
                positive_idx=pos_idx,
                num_negatives=self.num_negatives
            )
            negatives.append(hard_neg)
            
        return negatives


def create_bm25_index(documents: List[str]) -> BM25:
    """Factory function to create and fit BM25 index."""
    bm25 = BM25(k1=1.5, b=0.75)
    bm25.fit(documents)
    return bm25
