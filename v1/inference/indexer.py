import os
import json
import numpy as np
import torch
from typing import List, Dict, Any
from pathlib import Path

from data.processor import CharacterTrigramProcessor
from models.encoder import create_model


class Indexer:
    """
    Offline indexer for pre-computing document embeddings.
    
    This is the "asymmetric compute" principle:
    - Documents are encoded offline (once)
    - At query time, only the query needs encoding
    - Scoring is just a fast dot product
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        processor: CharacterTrigramProcessor,
        device: torch.device = None
    ):
        self.model = model
        self.processor = processor
        self.device = device or torch.device('cpu')
        self.model.to(self.device)
        self.model.eval()
        
    def encode_documents(
        self,
        documents: List[str],
        batch_size: int = 32,
        max_length: int = 30
    ) -> np.ndarray:
        """
        Encode a list of documents to dense vectors.
        
        Args:
            documents: List of document strings
            batch_size: Batch size for encoding
            
        Returns:
            (num_documents, embedding_dim) numpy array
        """
        all_embeddings = []
        
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            
            trigram_batch, char_batch = self.processor.process_batch(batch_docs)
            
            padded_trigram = []
            for tri in trigram_batch:
                if len(tri) < max_length:
                    tri = tri + [0] * (max_length - len(tri))
                padded_trigram.append(tri[:max_length])
            
            trigram_tensor = torch.tensor(padded_trigram, dtype=torch.long).to(self.device)
            char_tensor = torch.tensor(char_batch, dtype=torch.long).to(self.device)
            
            with torch.no_grad():
                embeddings = self.model.encode(trigram_tensor, char_tensor)
                
            all_embeddings.append(embeddings.cpu().numpy())
            
        return np.vstack(all_embeddings)
    
    def build_index(
        self,
        documents: List[str],
        document_ids: List[str] = None,
        index_path: str = None,
        ids_path: str = None
    ) -> Dict[str, Any]:
        """
        Build and save the document index.
        
        Args:
            documents: List of document strings
            document_ids: Optional list of document IDs
            index_path: Path to save embeddings
            ids_path: Path to save document IDs
            
        Returns:
            Dictionary with index metadata
        """
        if document_ids is None:
            document_ids = [f"doc_{i}" for i in range(len(documents))]
        
        print(f"Encoding {len(documents)} documents...")
        embeddings = self.encode_documents(documents)
        print(f"Embeddings shape: {embeddings.shape}")
        
        embeddings = embeddings.astype(np.float32)
        
        if index_path:
            os.makedirs(os.path.dirname(index_path) or '.', exist_ok=True)
            np.save(index_path, embeddings)
            print(f"Index saved to {index_path}")
            
        if ids_path:
            os.makedirs(os.path.dirname(ids_path) or '.', exist_ok=True)
            with open(ids_path, 'w', encoding='utf-8') as f:
                json.dump(document_ids, f, ensure_ascii=False, indent=2)
            print(f"Document IDs saved to {ids_path}")
        
        return {
            'num_documents': len(documents),
            'embedding_dim': embeddings.shape[1],
            'index_shape': embeddings.shape,
            'document_ids': document_ids
        }
    
    @staticmethod
    def load_index(index_path: str, ids_path: str = None) -> tuple:
        """Load pre-computed index from disk."""
        embeddings = np.load(index_path)
        
        document_ids = None
        if ids_path and os.path.exists(ids_path):
            with open(ids_path, 'r', encoding='utf-8') as f:
                document_ids = json.load(f)
                
        return embeddings, document_ids


def create_index(
    model_path: str,
    documents: List[str],
    document_ids: List[str] = None,
    output_dir: str = "output",
    batch_size: int = 32
) -> Dict[str, Any]:
    """
    Factory function to create document index from trained model.
    
    Args:
        model_path: Path to trained model checkpoint
        documents: List of documents to index
        document_ids: Optional list of document IDs (if None, uses documents as IDs)
        output_dir: Output directory for index files
        use_big_model: Whether to use the bigger model
        
    Returns:
        Index metadata dictionary
    """
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    config = checkpoint.get('config', None)
    
    processor = CharacterTrigramProcessor(
        vocab_size=config.trigram_vocab_size if config else 20000,
        max_length=50
    )
    
    is_sota_model = checkpoint.get('is_sota_model', False)
    is_big_model = 'big' in model_path.lower() or (checkpoint.get('is_big_model', False))
    
    if is_sota_model:
        print("Using SOTA model architecture for indexing")
        from models.sota_encoder import create_sota_model
        model = create_sota_model(
            trigram_vocab_size=config.trigram_vocab_size if config else 20000,
            char_vocab_size=processor.get_char_vocab_size(),
            output_dim=config.output_dim if config else 128
        )
    elif is_big_model:
        print("Using BIG model architecture for indexing")
        from models.big_encoder import create_big_model
        model = create_big_model(
            trigram_vocab_size=config.trigram_vocab_size if config else 20000,
            char_vocab_size=processor.get_char_vocab_size(),
            output_dim=config.output_dim if config else 192
        )
    else:
        print("Using SMALL model architecture for indexing")
        model = create_model(
            trigram_vocab_size=config.trigram_vocab_size if config else 20000,
            char_vocab_size=processor.get_char_vocab_size(),
            output_dim=config.output_dim if config else 128
        )
    model.load_state_dict(checkpoint['model_state_dict'])
    
    indexer = Indexer(model, processor)
    
    index_path = os.path.join(output_dir, 'index.npy')
    ids_path = os.path.join(output_dir, 'entities.json')
    
    metadata = indexer.build_index(
        documents=documents,
        document_ids=document_ids if document_ids is not None else documents,
        index_path=index_path,
        ids_path=ids_path
    )
    
    return metadata
