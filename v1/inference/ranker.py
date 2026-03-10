import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from data.processor import CharacterTrigramProcessor
from data.preprocessing import preprocess_query
from inference.hybrid import BM25
from models.encoder import create_model
from inference.indexer import Indexer


@dataclass
class SearchResult:
    """Single search result."""
    entity: str
    score: float
    rank: int


class Ranker:
    """
    Real-time ranker for fast query-document scoring.
    
    Uses the "asymmetric compute" pattern:
    1. Load pre-computed document embeddings (index)
    2. Encode query on-demand
    3. Fast vectorized dot product for scoring
    
    Optimizations:
    - Pre-loaded index in memory
    - Single query encoding forward pass
    - Vectorized numpy scoring
    - Optional INT8 quantization
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        processor: CharacterTrigramProcessor,
        index_embeddings: np.ndarray,
        document_entities: List[str],
        device: torch.device = None,
        use_quantization: bool = True,
        use_hybrid: bool = True,
        bm25_weight: float = 0.65
    ):
        self.model = model
        self.processor = processor
        self.index_embeddings = index_embeddings
        self.document_entities = document_entities
        self.device = device or torch.device('cpu')
        self.use_hybrid = use_hybrid
        self.bm25_weight = bm25_weight
        
        self.model.to(self.device)
        self.model.eval()
        
        if use_quantization:
            self.model = self._quantize_model()

        self.bm25 = BM25().fit(document_entities) if use_hybrid else None
            
    def _quantize_model(self) -> torch.nn.Module:
        """Apply dynamic quantization for faster inference."""
        try:
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {nn.Linear},
                dtype=torch.qint8
            )
            print("Model quantized to INT8")
            return quantized_model
        except Exception as e:
            print(f"Quantization failed: {e}, using FP32")
            return self.model
        
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query to dense vector."""
        variants = [query]
        normalized_query = preprocess_query(query)
        if normalized_query and normalized_query != query:
            variants.append(normalized_query)

        embeddings = []
        with torch.no_grad():
            for variant in variants:
                trigram_ids, char_ids = self.processor.process_batch([variant])
                trigram_tensor = torch.tensor(trigram_ids, dtype=torch.long).to(self.device)
                char_tensor = torch.tensor(char_ids, dtype=torch.long).to(self.device)
                query_embedding = self.model.encode(trigram_tensor, char_tensor)
                embeddings.append(query_embedding.cpu().numpy()[0])

        combined = np.mean(np.stack(embeddings, axis=0), axis=0)
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm

        return combined
    
    def score_query_dense(self, query: str) -> np.ndarray:
        """Dense-only scoring."""
        query_emb = self.encode_query(query)
        return np.dot(self.index_embeddings, query_emb)

    def score_query_lexical(self, query: str) -> np.ndarray:
        """BM25 lexical scoring."""
        if self.bm25 is None:
            return np.zeros(len(self.document_entities), dtype=np.float32)
        return self.bm25.score_batch(query)

    def score_query(self, query: str) -> np.ndarray:
        """Score query against all documents using best available retrieval."""
        dense_scores = self.score_query_dense(query)
        if self.bm25 is None:
            return dense_scores

        lexical_scores = self.score_query_lexical(query)
        lexical_norm = (lexical_scores - lexical_scores.min()) / (lexical_scores.max() - lexical_scores.min() + 1e-8)
        dense_norm = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min() + 1e-8)
        return self.bm25_weight * lexical_norm + (1.0 - self.bm25_weight) * dense_norm
    
    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> List[SearchResult]:
        """
        Search for top-k matching documents.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            
        Returns:
            List of SearchResult objects
        """
        scores = self.score_query(query)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            results.append(SearchResult(
                entity=self.document_entities[idx],
                score=float(scores[idx]),
                rank=rank + 1
            ))
            
        return results
    
    def benchmark(
        self,
        test_queries: List[str],
        num_runs: int = 100
    ) -> Dict[str, float]:
        """
        Benchmark inference speed.
        
        Args:
            test_queries: List of test queries
            num_runs: Number of runs for averaging
            
        Returns:
            Benchmark statistics
        """
        print(f"\nRunning benchmark ({num_runs} runs)...")
        
        latencies = []
        
        for _ in range(num_runs):
            query = test_queries[_ % len(test_queries)]
            
            start_time = time.perf_counter()
            _ = self.score_query(query)
            end_time = time.perf_counter()
            
            latencies.append((end_time - start_time) * 1000)
        
        latencies = np.array(latencies)
        
        return {
            'mean_ms': float(np.mean(latencies)),
            'std_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'p50_ms': float(np.percentile(latencies, 50)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
        }
    
    def get_model_size(self) -> int:
        """Get model size in bytes."""
        param_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        return param_size
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get memory usage in MB."""
        model_bytes = self.get_model_size()
        index_bytes = self.index_embeddings.nbytes
        
        return {
            'model_mb': model_bytes / (1024 * 1024),
            'index_mb': index_bytes / (1024 * 1024),
            'total_mb': (model_bytes + index_bytes) / (1024 * 1024)
        }


def load_ranker(
    model_path: str,
    index_path: str,
    entities_path: str,
    use_quantization: bool = True
) -> Ranker:
    """
    Factory function to load ranker from saved files.
    
    Args:
        model_path: Path to model checkpoint
        index_path: Path to index embeddings
        entities_path: Path to document entities
        use_quantization: Whether to apply quantization
        
    Returns:
        Loaded Ranker instance
    """
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    config = checkpoint.get('config', None)
    
    is_big_model = checkpoint.get('is_big_model', False)
    is_sota_model = checkpoint.get('is_sota_model', False)
    print(f"Loading model from: {model_path}")
    print(f"is_big_model detected: {is_big_model}")
    print(f"is_sota_model detected: {is_sota_model}")
    
    processor = CharacterTrigramProcessor(
        vocab_size=config.trigram_vocab_size if config else 20000,
        max_length=50
    )
    
    if is_sota_model:
        print("Using SOTA model architecture")
        from models.sota_encoder import create_sota_model
        model = create_sota_model(
            trigram_vocab_size=config.trigram_vocab_size if config else 20000,
            char_vocab_size=processor.get_char_vocab_size(),
            output_dim=config.output_dim if config else 128
        )
    elif is_big_model:
        print("Using BIG model architecture")
        from models.big_encoder import create_big_model
        model = create_big_model(
            trigram_vocab_size=config.trigram_vocab_size if config else 20000,
            char_vocab_size=processor.get_char_vocab_size(),
            output_dim=config.output_dim if config else 192
        )
    else:
        print("Using SMALL model architecture")
        model = create_model(
            trigram_vocab_size=config.trigram_vocab_size if config else 20000,
            char_vocab_size=processor.get_char_vocab_size(),
            output_dim=config.output_dim if config else 128
        )
    model.load_state_dict(checkpoint['model_state_dict'])
    
    embeddings, entities = Indexer.load_index(index_path, entities_path)
    
    ranker = Ranker(
        model=model,
        processor=processor,
        index_embeddings=embeddings,
        document_entities=entities,
        use_quantization=use_quantization
    )
    
    return ranker


def create_sample_ranker() -> Ranker:
    """Create a sample ranker for testing."""
    import json
    
    with open('data.json', 'r') as f:
        data = json.load(f)
    
    entities = list(set(item['target_entity'] for item in data))
    
    model = create_model()
    
    processor = CharacterTrigramProcessor()
    
    index_embeddings = np.random.randn(len(entities), 128).astype(np.float32)
    index_embeddings = index_embeddings / np.linalg.norm(index_embeddings, axis=1, keepdims=True)
    
    return Ranker(
        model=model,
        processor=processor,
        index_embeddings=index_embeddings,
        document_entities=entities,
        use_quantization=False
    )
