"""
Model factory for creating models using timm library.
Aligned with actual PyTorch implementation.
"""
import torch
import timm
from typing import Optional


def create_model(
    architecture: str = 'efficientnet_b0',
    num_classes: int = 2,
    pretrained: bool = True,
    **kwargs
) -> torch.nn.Module:
    """
    Create a model using timm library.
    
    Args:
        architecture: Model architecture name (timm model name)
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        **kwargs: Additional arguments
    
    Returns:
        PyTorch model
    """
    model = timm.create_model(
        architecture,
        pretrained=pretrained,
        num_classes=num_classes,
        **kwargs
    )
    return model


def load_model(
    model_path: str,
    architecture: str = 'efficientnet_b0',
    num_classes: int = 2,
    device: str = 'cuda'
) -> torch.nn.Module:
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint (.pth file)
        architecture: Model architecture name
        num_classes: Number of output classes
        device: Device to load model on
    
    Returns:
        Loaded PyTorch model in evaluation mode
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = timm.create_model(architecture, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model
