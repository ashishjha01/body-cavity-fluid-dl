"""
Validation script for model evaluation.
"""
import os
import argparse
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from evaluation.metrics import evaluate_model
from models.model_factory import load_model


def validate_model(
    model_path: str,
    test_dir: str,
    batch_size: int = 32,
    target_size: tuple = (224, 224)
):
    """
    Validate a trained model on test set.
    
    Args:
        model_path: Path to trained model
        test_dir: Test directory
        batch_size: Batch size
        target_size: Target image size
    """
    # Load model
    model = load_model(model_path)
    
    # Create test generator
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Evaluate
    metrics = evaluate_model(model, test_gen)
    
    print("Validation Results:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"AUC-ROC: {metrics['auc']:.4f}")
    
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate model')
    parser.add_argument('--model_path', required=True, help='Path to trained model')
    parser.add_argument('--test_dir', required=True, help='Test directory')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--target_size', type=int, nargs=2, default=[224, 224])
    
    args = parser.parse_args()
    validate_model(
        args.model_path,
        args.test_dir,
        args.batch_size,
        tuple(args.target_size)
    )

