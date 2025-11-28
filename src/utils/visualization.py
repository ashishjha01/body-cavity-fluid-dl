"""
Visualization utilities for model interpretation.
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List
import os


def plot_training_history(
    history,
    save_path: Optional[str] = None,
    metrics: List[str] = None
):
    """
    Plot training history.
    
    Args:
        history: Training history object
        save_path: Path to save figure
        metrics: List of metrics to plot
    """
    if metrics is None:
        metrics = ['accuracy', 'loss']
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        axes[i].plot(history.history[metric], label=f'Training {metric}')
        if f'val_{metric}' in history.history:
            axes[i].plot(history.history[f'val_{metric}'], label=f'Validation {metric}')
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel(metric.capitalize())
        axes[i].set_title(f'{metric.capitalize()} Over Time')
        axes[i].legend()
        axes[i].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def visualize_predictions(
    images: np.ndarray,
    predictions: np.ndarray,
    true_labels: np.ndarray,
    class_names: List[str] = ['Benign', 'Malignant'],
    save_path: Optional[str] = None,
    num_samples: int = 16
):
    """
    Visualize model predictions.
    
    Args:
        images: Array of images
        predictions: Array of predictions
        true_labels: Array of true labels
        class_names: Class names
        save_path: Path to save figure
        num_samples: Number of samples to visualize
    """
    num_samples = min(num_samples, len(images))
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.flatten()
    
    for i in range(num_samples):
        axes[i].imshow(images[i])
        pred_class = class_names[predictions[i]]
        true_class = class_names[true_labels[i]]
        color = 'green' if pred_class == true_class else 'red'
        axes[i].set_title(f'True: {true_class}\nPred: {pred_class}', color=color)
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

