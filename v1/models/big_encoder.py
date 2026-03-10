import torch
import torch.nn as nn
import torch.nn.functional as F


class TrigramEmbeddingBagV2(nn.Module):
    """Enhanced Trigram EmbeddingBag with learnable hashing."""
    
    def __init__(self, vocab_size: int, embedding_dim: int, num_hash_functions: int = 3):
        super().__init__()
        self.num_hash_functions = num_hash_functions
        
        self.embeddings = nn.ModuleList([
            nn.EmbeddingBag(
                num_embeddings=vocab_size,
                embedding_dim=embedding_dim,
                mode='mean',
                sparse=False
            ) for _ in range(num_hash_functions)
        ])
        
    def forward(self, trigram_ids: torch.Tensor) -> torch.Tensor:
        batch_size = trigram_ids.size(0)
        seq_len = trigram_ids.size(1)
        
        outputs = []
        for embedding_layer in self.embeddings:
            trigram_flat = trigram_ids.view(-1)
            offsets = torch.arange(0, batch_size * seq_len, seq_len, 
                                 dtype=torch.long, device=trigram_ids.device)
            
            embedded = embedding_layer(trigram_flat, offsets)
            outputs.append(embedded)
        
        combined = torch.stack(outputs, dim=1)
        return combined.mean(dim=1)


class DeepKimCNN(nn.Module):
    """Deeper Kim-CNN with residual connections."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_filters: int = 64,
        kernel_sizes: list = None,
        dropout: float = 0.2
    ):
        super().__init__()
        
        if kernel_sizes is None:
            kernel_sizes = [2, 3, 4, 5, 6]
            
        self.kernel_sizes = kernel_sizes
        self.num_filters = num_filters
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.input_conv = nn.Conv1d(embedding_dim, num_filters, kernel_size=1)
        self.input_bn = nn.BatchNorm1d(num_filters)
        
        self.convs = nn.ModuleList([
            nn.Conv1d(num_filters, num_filters, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(num_filters)
            for _ in kernel_sizes
        ])
        
        total_filters = num_filters * len(kernel_sizes)
        
        self.output_conv = nn.Conv1d(total_filters, num_filters * 2, kernel_size=1)
        self.output_bn = nn.BatchNorm1d(num_filters * 2)
        
        self.fc = nn.Linear(num_filters * 2, num_filters * 2)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(char_ids)
        embedded = embedded.transpose(1, 2)
        
        x = self.input_conv(embedded)
        x = self.input_bn(x)
        x = F.gelu(x)
        
        conv_outputs = []
        for conv, bn in zip(self.convs, self.bns):
            conv_out = conv(x)
            conv_out = bn(conv_out)
            conv_out = F.gelu(conv_out)
            pooled = F.max_pool1d(conv_out, conv_out.size(2))
            conv_outputs.append(pooled.squeeze(2))
        
        combined = torch.cat(conv_outputs, dim=1)
        
        x = self.output_conv(combined.unsqueeze(2))
        x = x.squeeze(2)
        x = self.output_bn(x)
        x = F.gelu(x)
        
        x = self.fc(x)
        x = F.gelu(x)
        x = self.dropout(x)
        
        return x


class AttentionPooling(nn.Module):
    """Attention-based pooling for variable length inputs."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        attn_weights = self.attention(x)
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask.unsqueeze(-1) == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=1)
        
        pooled = (x * attn_weights).sum(dim=1)
        
        return pooled


class BiEncoderV2(nn.Module):
    """
    Bigger Bi-Encoder V2 with enhanced architecture.
    
    Target: 3-5M parameters (still under 10M constraint)
    """
    
    def __init__(
        self,
        trigram_vocab_size: int = 20000,
        char_vocab_size: int = 128,
        trigram_embedding_dim: int = 128,
        char_embedding_dim: int = 128,
        cnn_num_filters: int = 64,
        output_dim: int = 192,
        dropout: float = 0.2,
        num_hash_functions: int = 3
    ):
        super().__init__()
        
        self.trigram_encoder = TrigramEmbeddingBagV2(
            vocab_size=trigram_vocab_size,
            embedding_dim=trigram_embedding_dim,
            num_hash_functions=num_hash_functions
        )
        
        self.cnn_stream = DeepKimCNN(
            vocab_size=char_vocab_size,
            embedding_dim=char_embedding_dim,
            num_filters=cnn_num_filters,
            kernel_sizes=[2, 3, 4, 5],
            dropout=dropout
        )
        
        cnn_output_dim = cnn_num_filters * 2
        
        fusion_input_dim = trigram_embedding_dim + cnn_output_dim
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_input_dim),
            nn.LayerNorm(fusion_input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_input_dim, output_dim * 2),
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
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def encode(self, trigram_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        trigram_emb = self.trigram_encoder(trigram_ids)
        
        cnn_emb = self.cnn_stream(char_ids)
        
        combined = torch.cat([trigram_emb, cnn_emb], dim=1)
        
        output = self.fusion(combined)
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


def create_big_model(
    trigram_vocab_size: int = 20000,
    char_vocab_size: int = 128,
    output_dim: int = 192
) -> BiEncoderV2:
    """Factory function to create bigger model."""
    return BiEncoderV2(
        trigram_vocab_size=trigram_vocab_size,
        char_vocab_size=char_vocab_size,
        trigram_embedding_dim=128,
        char_embedding_dim=128,
        cnn_num_filters=64,
        output_dim=output_dim,
        dropout=0.2,
        num_hash_functions=3
    )
