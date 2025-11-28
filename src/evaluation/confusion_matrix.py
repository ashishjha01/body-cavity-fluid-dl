"""
Confusion matrix generation and visualization.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from typing import Optional


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list = ['Benign', 'Malignant'],
    save_path: Optional[str] = None
):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Class names
        save_path: Path to save figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Print confusion matrix in text format.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print("\nConfusion Matrix:")
        print("                Predicted")
        print("                Benign  Malignant")
        print(f"Actual  Benign    {tn:4d}      {fp:4d}")
        print(f"        Malignant {fn:4d}      {tp:4d}")
    else:
        print("\nConfusion Matrix:")
        print(cm)

