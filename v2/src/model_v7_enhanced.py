"""
v7.2 - ENHANCED WITH PHONETIC + BETTER MINHASH
===============================================
Improvements:
- Better MinHash with more hashes
- Phonetic matching for typos
- Hybrid scoring
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple


class EnhancedMinHash:
    """Enhanced MinHash with better collision handling."""
    
    def __init__(self, num_hashes: int = 96, ngram_size: int = 3):
        self.num_hashes = num_hashes
        self.ngram_size = ngram_size
        self.seeds = [i * 2654435761 for i in range(num_hashes)]
        self._cache = {}
    
    def _get_ngrams(self, text: str) -> set:
        text = text.lower()
        ngrams = set()
        # Multiple n-gram sizes for better coverage
        for n in [2, 3, 4]:
            for i in range(len(text) - n + 1):
                ngrams.add(text[i:i+n])
        return ngrams if ngrams else {text}
    
    def _minhash_signature(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        
        ngrams = self._get_ngrams(text)
        signature = np.zeros(self.num_hashes, dtype=np.uint32)
        
        for i, seed in enumerate(self.seeds):
            min_hash = 2**32 - 1
            for ngram in ngrams:
                h = hash((ngram, seed)) & 0xFFFFFFFF
                min_hash = min(min_hash, h)
            signature[i] = min_hash
        
        self._cache[text] = signature
        return signature
    
    def similarity(self, text1: str, text2: str) -> float:
        sig1 = self._minhash_signature(text1)
        sig2 = self._minhash_signature(text2)
        return np.mean(sig1 == sig2)
    
    def filter_candidates(self, query: str, candidates: List[str], top_k: int = 50) -> List[int]:
        query_sig = self._minhash_signature(query)
        scores = []
        
        for idx, cand in enumerate(candidates):
            cand_sig = self._minhash_signature(cand)
            score = np.mean(query_sig == cand_sig)
            scores.append((idx, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in scores[:top_k]]


class PhoneticMatcher:
    """Simple phonetic matching for typo robustness."""
    
    def __init__(self):
        # Common phonetic substitutions
        self.phonetic_map = {
            'ph': 'f', 'gh': 'f', 'ck': 'k', 'ch': 'x',
            'sh': 'x', 'th': 't', 'wh': 'w', 'kh': 'k'
        }
    
    def _phonetic_encode(self, text: str) -> str:
        text = text.lower()
        
        # Apply phonetic rules
        for pattern, replacement in self.phonetic_map.items():
            text = text.replace(pattern, replacement)
        
        # Remove vowels except first char
        if len(text) > 0:
            result = text[0]
            for char in text[1:]:
                if char not in 'aeiou':
                    result += char
        else:
            result = text
        
        return result
    
    def similarity(self, text1: str, text2: str) -> float:
        """Phonetic similarity (0-1)."""
        p1 = self._phonetic_encode(text1)
        p2 = self._phonetic_encode(text2)
        
        # Simple edit distance
        if len(p1) == 0 or len(p2) == 0:
            return 0.0
        
        # Jaccard similarity on characters
        set1 = set(p1)
        set2 = set(p2)
        
        if len(set1 | set2) == 0:
            return 1.0
        
        return len(set1 & set2) / len(set1 | set2)


class LightweightCNN(nn.Module):
    """Lightweight CNN - 311K params."""
    
    def __init__(self, embed_dim: int = 128, max_len: int = 64):
        super().__init__()
        
        self.vocab_size = 70
        self.max_len = max_len
        
        self.char_embed = nn.Embedding(self.vocab_size, 16, padding_idx=0)
        
        self.conv1 = nn.Conv1d(16, 128, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool1d(2)
        
        self.fc1 = nn.Linear(128 * 4, 256)
        self.fc2 = nn.Linear(256, embed_dim)
        self.dropout = nn.Dropout(0.2)
        
    def _char_to_idx(self, char: str) -> int:
        if 'a' <= char <= 'z':
            return ord(char) - ord('a') + 1
        elif '0' <= char <= '9':
            return 26 + ord(char) - ord('0') + 1
        elif char == ' ':
            return 37
        else:
            return 38
    
    def _text_to_tensor(self, text: str) -> torch.Tensor:
        text = text.lower()[:self.max_len]
        indices = [self._char_to_idx(c) for c in text]
        
        if len(indices) < self.max_len:
            indices += [0] * (self.max_len - len(indices))
        
        return torch.tensor(indices, dtype=torch.long)
    
    def forward(self, texts: List[str]) -> torch.Tensor:
        x = torch.stack([self._text_to_tensor(t) for t in texts])
        
        x = self.char_embed(x)
        x = x.transpose(1, 2)
        
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        
        x = F.adaptive_max_pool1d(x, 4)
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        x = F.normalize(x, p=2, dim=1)
        
        return x


class EnhancedSearchRanker(nn.Module):
    """Enhanced ranker with phonetic matching."""
    
    def __init__(self, embed_dim: int = 128, use_cnn: bool = True):
        super().__init__()
        
        self.minhash = EnhancedMinHash(num_hashes=96, ngram_size=3)
        self.phonetic = PhoneticMatcher()
        self.cnn = LightweightCNN(embed_dim=embed_dim)
        self.use_cnn = use_cnn
        
    def forward(self, query: str, candidates: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        if len(candidates) == 0:
            return []
        
        # Stage 1: MinHash filtering
        if len(candidates) > 50:
            top_indices = self.minhash.filter_candidates(query, candidates, top_k=50)
            filtered_candidates = [candidates[i] for i in top_indices]
        else:
            filtered_candidates = candidates
        
        # Stage 2: Hybrid scoring
        if self.use_cnn and len(filtered_candidates) > 0:
            with torch.no_grad():
                # CNN scores
                query_emb = self.cnn([query])
                cand_embs = self.cnn(filtered_candidates)
                cnn_scores = torch.mm(query_emb, cand_embs.t()).squeeze(0).cpu().numpy()
                
                # Phonetic scores
                phonetic_scores = np.array([
                    self.phonetic.similarity(query, c) for c in filtered_candidates
                ])
                
                # Substring scores
                query_lower = query.lower()
                substring_scores = np.array([
                    1.0 if query_lower in c.lower() or c.lower() in query_lower else 0.0
                    for c in filtered_candidates
                ])
                
                # Hybrid scoring
                scores = 0.6 * cnn_scores + 0.25 * phonetic_scores + 0.15 * substring_scores
        else:
            scores = np.array([self.minhash.similarity(query, c) for c in filtered_candidates])
        
        top_k_actual = min(top_k, len(filtered_candidates))
        top_k_idx = np.argsort(scores)[-top_k_actual:][::-1]
        
        results = [
            (filtered_candidates[i], float(scores[i]))
            for i in top_k_idx
        ]
        
        return results


if __name__ == "__main__":
    print("v7.2 - Enhanced Model")
    model = EnhancedSearchRanker(embed_dim=128)
    total_params = sum(p.numel() for p in model.cnn.parameters())
    print(f"Parameters: {total_params:,}")
    print(f"Model Size: {total_params * 4 / 1024 / 1024:.2f} MB")
