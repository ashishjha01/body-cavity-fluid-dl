"""
Tests for model architectures.
"""
import pytest
import numpy as np
import tensorflow as tf
from src.models.model_factory import create_model


def test_create_resnet50():
    """Test ResNet50 model creation."""
    model = create_model(
        architecture='resnet50',
        input_shape=(224, 224, 3),
        num_classes=2,
        pretrained=False
    )
    
    assert model is not None
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 2)


def test_create_vgg16():
    """Test VGG16 model creation."""
    model = create_model(
        architecture='vgg16',
        input_shape=(224, 224, 3),
        num_classes=2,
        pretrained=False
    )
    
    assert model is not None
    assert model.output_shape == (None, 2)


def test_model_forward_pass():
    """Test model forward pass."""
    model = create_model(
        architecture='resnet50',
        input_shape=(224, 224, 3),
        num_classes=2,
        pretrained=False
    )
    
    # Create dummy input
    dummy_input = np.random.random((1, 224, 224, 3))
    
    # Forward pass
    output = model.predict(dummy_input, verbose=0)
    
    assert output.shape == (1, 2)
    assert np.allclose(output.sum(axis=1), 1.0)  # Softmax probabilities sum to 1


if __name__ == '__main__':
    pytest.main([__file__])

