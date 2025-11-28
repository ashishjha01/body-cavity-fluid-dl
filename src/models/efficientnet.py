"""
EfficientNet model implementation for body cavity fluid cytology
"""
import torch
import torch.nn as nn
import timm
from typing import Optional


class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-based classifier for benign/malignant cell classification.
    """
    
    def __init__(
        self,
        model_name: str = 'efficientnet_b0',
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        """
        Initialize EfficientNet classifier.
        
        Args:
            model_name: EfficientNet variant (b0, b1, b2, etc.)
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            dropout: Dropout rate
        """
        super(EfficientNetClassifier, self).__init__()
        
        # Load pretrained EfficientNet
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            global_pool=''
        )
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            feature_dim = features.shape[1]
        
        # Custom classifier head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            Logits (B, num_classes)
        """
        # Extract features
        features = self.backbone(x)
        
        # Global pooling
        if len(features.shape) == 4:  # (B, C, H, W)
            features = self.global_pool(features)
            features = features.view(features.size(0), -1)
        
        # Classifier
        features = self.dropout(features)
        logits = self.classifier(features)
        
        return logits


def create_efficientnet(
    model_name: str = 'efficientnet_b0',
    num_classes: int = 2,
    pretrained: bool = True,
    **kwargs
) -> EfficientNetClassifier:
    """
    Factory function to create EfficientNet model.
    
    Args:
        model_name: EfficientNet variant
        num_classes: Number of classes
        pretrained: Use pretrained weights
        **kwargs: Additional arguments
    
    Returns:
        EfficientNetClassifier model
    """
    return EfficientNetClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        **kwargs
    )

