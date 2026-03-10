import torch
import torch.nn as nn
import torch.nn.functional as F


class EnhancedTrigramEncoder(nn.Module):
    """
    Enhanced Trigram Encoder with:
    - Multi-head attention pooling
    - Character-level convolutions with different kernel sizes
    - Residual connections
    - Layer normalization
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            mode='mean',
            sparse=False
        )
        
        self.char_conv = nn.ModuleList([
            nn.Conv1d(embedding_dim, embedding_dim // 2, kernel_size=k, padding=k//2)
            for k in [2, 3, 4]
        ])
        
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, trigram_ids: torch.Tensor) -> torch.Tensor:
        batch_size = trigram_ids.size(0)
        seq_len = trigram_ids.size(1)
        
        trigram_flat = trigram_ids.view(-1)
        offsets = torch.arange(0, batch_size * seq_len, seq_len, 
                             dtype=torch.long, device=trigram_ids.device)
        
        embedded = self.embedding(trigram_flat, offsets)
        embedded = embedded.view(batch_size, seq_len, -1)
        
        embedded_t = embedded.transpose(1, 2)
        conv_outs = []
        for conv in self.char_conv:
            conv_out = F.gelu(conv(embedded_t))
            conv_outs.append(conv_out)
        
        combined = torch.cat(conv_outs, dim=1)
        combined = combined.transpose(1, 2)
        
        attn_out, _ = self.attention(combined, combined, combined)
        combined = combined + attn_out
        
        output = self.layer_norm(combined)
        output = self.dropout(output)
        
        return output.mean(dim=1)


class EnhancedKimCNN(nn.Module):
    """
    Enhanced Kim-CNN with:
    - Residual connections
    - Deeper networks
    - Batch normalization
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_filters: int = 32,
        kernel_sizes: list = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if kernel_sizes is None:
            kernel_sizes = [2, 3, 4, 5]
            
        self.kernel_sizes = kernel_sizes
        self.num_filters = num_filters
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        
        self.bn = nn.ModuleList([
            nn.BatchNorm1d(num_filters)
            for _ in kernel_sizes
        ])
        
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_filters * len(kernel_sizes))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(char_ids)
        embedded = embedded.transpose(1, 2)
        
        conv_outputs = []
        for conv, bn in zip(self.convs, self.bn):
            conv_out = conv(embedded)
            conv_out = bn(conv_out)
            conv_out = F.gelu(conv_out)
            pooled = F.max_pool1d(conv_out, conv_out.size(2))
            conv_outputs.append(pooled.squeeze(2))
            
        output = torch.cat(conv_outputs, dim=1)
        output = self.fc(output)
        output = F.gelu(output)
        output = self.dropout(output)
        
        return output


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention based fusion for combining different streams.
    """
    
    def __init__(self, dim1: int, dim2: int, output_dim: int):
        super().__init__()
        
        self.query_proj = nn.Linear(dim1, output_dim)
        self.key_proj = nn.Linear(dim2, output_dim)
        self.value_proj = nn.Linear(dim2, output_dim)
        
        self.attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        self.norm = nn.LayerNorm(output_dim)
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        query = self.query_proj(x1).unsqueeze(1)
        key = self.key_proj(x2).unsqueeze(1)
        value = self.value_proj(x2).unsqueeze(1)
        
        attn_out, _ = self.attention(query, key, value)
        
        output = x1 + attn_out.squeeze(1)
        output = self.norm(output)
        
        return output


class EnhancedHybridEncoder(nn.Module):
    """
    Enhanced Hybrid Trigram Bi-Encoder with:
    - Better architecture with attention mechanisms
    - Cross-attention fusion
    - Deeper networks
    - More regularization
    """
    
    def __init__(
        self,
        trigram_vocab_size: int = 20000,
        char_vocab_size: int = 128,
        trigram_embedding_dim: int = 64,
        char_embedding_dim: int = 64,
        cnn_num_filters: int = 48,
        output_dim: int = 128,
        dropout: float = 0.15
    ):
        super().__init__()
        
        self.trigram_encoder = EnhancedTrigramEncoder(
            vocab_size=trigram_vocab_size,
            embedding_dim=trigram_embedding_dim,
            num_heads=4,
            dropout=dropout
        )
        
        self.cnn_stream = EnhancedKimCNN(
            vocab_size=char_vocab_size,
            embedding_dim=char_embedding_dim,
            num_filters=cnn_num_filters,
            kernel_sizes=[2, 3, 4, 5],
            dropout=dropout
        )
        
        cnn_output_dim = cnn_num_filters * 4
        
        self.fusion = CrossAttentionFusion(
            dim1=trigram_embedding_dim,
            dim2=cnn_output_dim,
            output_dim=output_dim
        )
        
        self.output_proj = nn.Sequential(
            nn.Linear(output_dim, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def encode(self, trigram_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        trigram_emb = self.trigram_encoder(trigram_ids)
        cnn_emb = self.cnn_stream(char_ids)
        
        fused = self.fusion(trigram_emb, cnn_emb)
        
        output = self.output_proj(fused)
        output = F.normalize(output, p=2, dim=1)
        
        return output
    
    def forward(self, batch: dict) -> dict:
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
        return sum(p.numel() for p in self.parameters())


def create_enhanced_model(
    trigram_vocab_size: int = 20000,
    char_vocab_size: int = 128,
    output_dim: int = 128
) -> EnhancedHybridEncoder:
    """Factory function to create enhanced model."""
    return EnhancedHybridEncoder(
        trigram_vocab_size=trigram_vocab_size,
        char_vocab_size=char_vocab_size,
        trigram_embedding_dim=64,
        char_embedding_dim=64,
        cnn_num_filters=48,
        output_dim=output_dim,
        dropout=0.15
    )
