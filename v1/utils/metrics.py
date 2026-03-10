import numpy as np
from typing import List, Dict, Any, Tuple
import json


def recall_at_k(
    predictions: List[str],
    ground_truth: List[str],
    k: int = 5
) -> float:
    """
    Calculate Recall@K.
    
    Args:
        predictions: List of predicted entity IDs (ranked)
        ground_truth: List of relevant entity IDs
        k: Number of top predictions to consider
        
    Returns:
        Recall@K score
    """
    if not ground_truth:
        return 0.0
    
    predictions_k = set(predictions[:k])
    ground_truth_set = set(ground_truth)
    
    hits = len(predictions_k.intersection(ground_truth_set))
    
    return hits / len(ground_truth_set)


def mean_reciprocal_rank(
    predictions: List[str],
    ground_truth: List[str]
) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).
    
    Args:
        predictions: List of predicted entity IDs (ranked)
        ground_truth: List of relevant entity IDs
        
    Returns:
        MRR score
    """
    if not ground_truth:
        return 0.0
    
    ground_truth_set = set(ground_truth)
    
    for rank, pred in enumerate(predictions, 1):
        if pred in ground_truth_set:
            return 1.0 / rank
            
    return 0.0


def ndcg_at_k(
    predictions: List[str],
    ground_truth: List[str],
    k: int = 5
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG@K).
    
    Args:
        predictions: List of predicted entity IDs (ranked)
        ground_truth: List of relevant entity IDs
        k: Number of top predictions to consider
        
    Returns:
        NDCG@K score
    """
    if not ground_truth:
        return 0.0
    
    ground_truth_set = set(ground_truth)
    
    dcg = 0.0
    for rank, pred in enumerate(predictions[:k], 1):
        if pred in ground_truth_set:
            dcg += 1.0 / np.log2(rank + 1)
    
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(k, len(ground_truth)) + 1))
    
    if idcg == 0:
        return 0.0
        
    return dcg / idcg


def evaluate_predictions(
    predictions: List[List[str]],
    ground_truths: List[List[str]],
    k: int = 5
) -> Dict[str, float]:
    """
    Evaluate a list of predictions against ground truths.
    
    Args:
        predictions: List of prediction lists
        ground_truths: List of ground truth lists
        k: K value for metrics
        
    Returns:
        Dictionary of metric scores
    """
    recall_scores = []
    mrr_scores = []
    ndcg_scores = []
    
    for preds, truths in zip(predictions, ground_truths):
        recall_scores.append(recall_at_k(preds, truths, k))
        mrr_scores.append(mean_reciprocal_rank(preds, truths))
        ndcg_scores.append(ndcg_at_k(preds, truths, k))
        
    return {
        f'recall@{k}': float(np.mean(recall_scores)),
        'mrr': float(np.mean(mrr_scores)),
        f'ndcg@{k}': float(np.mean(ndcg_scores)),
    }


def load_test_data(data_path: str) -> List[Dict[str, Any]]:
    """Load test data from JSON file."""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def evaluate_ranker(
    ranker,
    test_data: List[Dict[str, Any]],
    k: int = 5
) -> Dict[str, float]:
    """
    Evaluate ranker on test data.
    
    Args:
        ranker: Loaded Ranker instance
        test_data: List of test examples with 'query' and 'target_entity'
        k: K value for metrics
        
    Returns:
        Dictionary of evaluation metrics
    """
    predictions = []
    ground_truths = []
    
    for item in test_data:
        query = item['query']
        true_entity = item['target_entity']
        
        results = ranker.search(query, top_k=k)
        pred_entities = [r.entity for r in results]
        
        predictions.append(pred_entities)
        ground_truths.append([true_entity])
        
    metrics = evaluate_predictions(predictions, ground_truths, k)
    
    return metrics


class MetricsTracker:
    """Track metrics during training."""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_recall': [],
            'val_mrr': [],
            'val_ndcg': []
        }
        
    def update(self, **kwargs):
        """Update metrics."""
        for key, value in kwargs.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)
            
    def get_best(self, metric: str) -> float:
        """Get best value for a metric."""
        if metric not in self.history or not self.history[metric]:
            return 0.0
        return max(self.history[metric])
    
    def summary(self) -> Dict[str, Any]:
        """Get summary of all metrics."""
        return {
            'best_train_loss': min(self.history.get('train_loss', [0])),
            'best_val_recall': self.get_best('val_recall'),
            'best_val_mrr': self.get_best('val_mrr'),
            'best_val_ndcg': self.get_best('val_ndcg'),
        }
