"""
Tests for image preprocessing functions.
"""
import pytest
import numpy as np
from src.data_preparation.image_preprocessing import ImagePreprocessor


def test_image_preprocessor():
    """Test ImagePreprocessor class."""
    preprocessor = ImagePreprocessor(
        target_size=(224, 224),
        normalize=True
    )
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Preprocess
    processed = preprocessor.preprocess(dummy_image)
    
    # Check output shape
    assert processed.shape == (224, 224, 3)
    
    # Check normalization
    assert processed.max() <= 1.0
    assert processed.min() >= 0.0


def test_preprocessor_without_normalization():
    """Test preprocessor without normalization."""
    preprocessor = ImagePreprocessor(
        target_size=(224, 224),
        normalize=False
    )
    
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    processed = preprocessor.preprocess(dummy_image)
    
    assert processed.shape == (224, 224, 3)
    assert processed.dtype == np.uint8


if __name__ == '__main__':
    pytest.main([__file__])

