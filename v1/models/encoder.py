import torch
import torch.nn as nn
import torch.nn.functional as F


class TrigramEmbeddingBag(nn.Module):
    """
    Trigram EmbeddingBag stream for fast global semantic encoding.
    
    Uses PyTorch EmbeddingBag which:
    - Computes sums/means without instantiating intermediate embeddings
    - Is highly optimized in fused C++ kernels
    - Avoids memory allocation overhead
    
    This handles the "embedding bottleneck" in CPU inference.
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int, mode: str = 'mean'):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            mode=mode,
            sparse=False
        )
        self.mode = mode
        
    def forward(self, trigram_ids: torch.Tensor, offsets: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            trigram_ids: (batch, seq_len) - trigram indices for each sample in batch
            
        Returns:
            (batch, embedding_dim) - pooled trigram embeddings
        """
        batch_size = trigram_ids.size(0)
        seq_len = trigram_ids.size(1)
        
        trigram_flat = trigram_ids.view(-1)
        
        offsets = torch.arange(0, batch_size * seq_len, seq_len, dtype=torch.long, device=trigram_ids.device)
        
        return self.embedding(trigram_flat, offsets)


class KimCNN(nn.Module):
    """
    Kim-CNN: Multi-scale Convolutional Neural Network for text encoding.
    
    Based on "Convolutional Neural Networks for Sentence Classification" (Kim, 2014).
    Uses parallel convolutions with different kernel sizes to capture:
    - Local character patterns (bigrams, trigrams, 4-grams)
    - Phonetic similarities
    
    Unlike C-DSSM, operates directly on raw characters to avoid the 
    word-pooling convolution paradox on short queries.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_filters: int = 32,
        kernel_sizes: list = [2, 3, 4],
        activation: str = 'gelu'
    ):
        super().__init__()
        
        self.kernel_sizes = kernel_sizes
        self.num_filters = num_filters
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        
        self.activation = nn.GELU() if activation == 'gelu' else nn.ReLU()
        
    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            char_ids: (batch, seq_len) - raw character indices
            
        Returns:
            (batch, num_filters * len(kernel_sizes)) - pooled CNN features
        """
        embedded = self.embedding(char_ids)
        embedded = embedded.transpose(1, 2)
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = self.activation(conv(embedded))
            pooled = F.max_pool1d(conv_out, conv_out.size(2))
            conv_outputs.append(pooled.squeeze(2))
            
        return torch.cat(conv_outputs, dim=1)


class FusionMLP(nn.Module):
    """Fusion MLP to combine multi-stream encodings."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.layer_norm(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


class HybridTrigramBiEncoder(nn.Module):
    """
    Hybrid Trigram Bi-Encoder (HTBE)
    
    A dual-stream encoder that combines:
    1. Trigram EmbeddingBag (global semantic, fast)
    2. Kim-CNN (local phonetic patterns)
    
    Architecture inspired by:
    - C-DSSM (Microsoft, 2014) - character trigrams
    - Kim-CNN (2014) - parallel convolutions
    - T-FREE (2024) - hashed subword
    
    Optimizations:
    - EmbeddingBag for CPU efficiency
    - Direct character CNN avoids padding issues
    - Shared weights between query/document encoder
    """
    
    def __init__(
        self,
        trigram_vocab_size: int = 20000,
        char_vocab_size: int = 128,
        trigram_embedding_dim: int = 64,
        char_embedding_dim: int = 64,
        cnn_num_filters: int = 32,
        cnn_kernel_sizes: list = [2, 3, 4],
        output_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.trigram_stream = TrigramEmbeddingBag(
            vocab_size=trigram_vocab_size,
            embedding_dim=trigram_embedding_dim
        )
        
        self.cnn_stream = KimCNN(
            vocab_size=char_vocab_size,
            embedding_dim=char_embedding_dim,
            num_filters=cnn_num_filters,
            kernel_sizes=cnn_kernel_sizes
        )
        
        cnn_output_dim = cnn_num_filters * len(cnn_kernel_sizes)
        fusion_input_dim = trigram_embedding_dim + cnn_output_dim
        
        self.fusion = FusionMLP(
            input_dim=fusion_input_dim,
            hidden_dim=output_dim,
            output_dim=output_dim
        )
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using Xavier/Glorot initialization."""
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def encode(self, trigram_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        """
        Encode text to dense embedding.
        
        Args:
            trigram_ids: (batch, trigram_seq_len) - hashed trigram indices
            char_ids: (batch, char_seq_len) - raw character indices
            
        Returns:
            (batch, output_dim) - normalized embedding
        """
        trigram_emb = self.trigram_stream(trigram_ids)
        
        cnn_emb = self.cnn_stream(char_ids)
        
        combined = torch.cat([trigram_emb, cnn_emb], dim=1)
        
        combined = self.dropout(combined)
        
        output = self.fusion(combined)
        
        output = F.normalize(output, p=2, dim=1)
        
        return output
    
    def forward(self, batch: dict) -> dict:
        """
        Forward pass for training.
        
        Args:
            batch: Dictionary containing:
                - query_trigram_ids, query_char_ids
                - positive_trigram_ids, positive_char_ids
                - negative_trigram_ids, negative_char_ids
                
        Returns:
            Dictionary with embeddings for queries, positives, negatives
        """
        query_emb = self.encode(batch['query_trigram_ids'], batch['query_char_ids'])
        
        pos_emb = self.encode(batch['positive_trigram_ids'], batch['positive_char_ids'])
        
        neg_batch_size = batch['negative_trigram_ids'].size(0)
        num_negatives = batch['negative_trigram_ids'].size(1)
        
        neg_trigram_flat = batch['negative_trigram_ids'].view(neg_batch_size * num_negatives, -1)
        neg_char_flat = batch['negative_char_ids'].view(neg_batch_size * num_negatives, -1)
        
        neg_emb = self.encode(neg_trigram_flat, neg_char_flat)
        neg_emb = neg_emb.view(neg_batch_size, num_negatives, -1)
        
        return {
            'query_embeddings': query_emb,
            'positive_embeddings': pos_emb,
            'negative_embeddings': neg_emb,
        }
    
    def get_num_params(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def create_model(
    trigram_vocab_size: int = 20000,
    char_vocab_size: int = 128,
    output_dim: int = 128
) -> HybridTrigramBiEncoder:
    """Factory function to create the model."""
    return HybridTrigramBiEncoder(
        trigram_vocab_size=trigram_vocab_size,
        char_vocab_size=char_vocab_size,
        trigram_embedding_dim=64,
        char_embedding_dim=64,
        cnn_num_filters=32,
        cnn_kernel_sizes=[2, 3, 4],
        output_dim=output_dim,
        dropout=0.1
    )
