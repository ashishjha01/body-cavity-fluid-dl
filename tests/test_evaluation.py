"""
Tests for evaluation metrics.
"""
import pytest
import numpy as np
from src.evaluation.metrics import calculate_metrics


def test_calculate_metrics():
    """Test metrics calculation."""
    # Create dummy predictions
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.6, 0.9])
    
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    
    assert 'accuracy' in metrics
    assert 'precision' in metrics
    assert 'recall' in metrics
    assert 'sensitivity' in metrics
    assert 'specificity' in metrics
    assert 'auc' in metrics
    assert 'confusion_matrix' in metrics
    
    # Check metric ranges
    assert 0.0 <= metrics['accuracy'] <= 1.0
    assert 0.0 <= metrics['auc'] <= 1.0


if __name__ == '__main__':
    pytest.main([__file__])

