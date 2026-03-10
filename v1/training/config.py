from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrainingConfig:
    """
    Hyperparameters for model training.
    
    Research-backed defaults:
    - temperature=0.05 per multi-positive CL findings [arxiv:2403.10939]
    - batch_size=128 for richer in-batch negatives [DPR, Karpukhin 2020]
    - num_negatives=7 explicit hard negatives [STAR, arxiv:2104.08051]
    - Two-stage training: warm-up (10 epochs) + hard negative refinement (15 epochs)
    """
    
    # Model
    trigram_vocab_size: int = 20000
    char_vocab_size: int = 128
    embedding_dim: int = 64
    cnn_num_filters: int = 32
    cnn_kernel_sizes: List[int] = None
    output_dim: int = 128
    dropout: float = 0.12
    
    # Training
    batch_size: int = 128
    num_epochs: int = 25
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    temperature: float = 0.05
    
    # Data
    augmentation_multiplier: int = 5
    num_negatives: int = 7
    max_trigram_length: int = 30
    max_char_length: int = 50
    
    # Optimization
    warmup_steps: int = 200
    grad_clip: float = 1.0
    
    # SOTA Training Features
    self_teach_weight: float = 0.2
    multi_positive_weight: float = 0.3
    hard_neg_ratio: float = 0.5
    warmup_epochs: int = 10
    use_hard_negatives: bool = True
    use_self_teaching: bool = True
    use_multi_positive: bool = True
    
    # Loss
    loss_type: str = 'sota'
    
    # Paths
    data_path: str = "data.json"
    output_dir: str = "output"
    
    def __post_init__(self):
        if self.cnn_kernel_sizes is None:
            self.cnn_kernel_sizes = [2, 3, 4, 5]


@dataclass
class InferenceConfig:
    """Configuration for inference."""
    
    model_path: str = "output/model.pt"
    index_path: str = "output/index.npy"
    entities_path: str = "output/entities.json"
    
    # Model (should match training)
    trigram_vocab_size: int = 20000
    char_vocab_size: int = 128
    output_dim: int = 128
    
    # Inference
    top_k: int = 5
    batch_size: int = 1
    
    # Quantization
    use_quantization: bool = True


DEFAULT_CONFIG = TrainingConfig()
