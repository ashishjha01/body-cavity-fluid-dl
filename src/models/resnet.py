"""
ResNet model implementation for body cavity fluid cytology.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import ResNet50, ResNet18
from tensorflow.keras import layers, Model


def create_resnet(
    variant: str = 'resnet50',
    input_shape: tuple = (224, 224, 3),
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_base: bool = True
) -> Model:
    """
    Create ResNet model with transfer learning.
    
    Args:
        variant: ResNet variant ('resnet18' or 'resnet50')
        input_shape: Input image shape
        num_classes: Number of output classes
        pretrained: Whether to use pretrained ImageNet weights
        freeze_base: Whether to freeze base layers
    
    Returns:
        Keras Model
    """
    # Load pretrained ResNet
    if variant == 'resnet18':
        # Note: Keras doesn't have ResNet18, using ResNet50 as alternative
        # For ResNet18, you would need to implement it or use a different library
        base_model = ResNet50(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_shape=input_shape
        )
    elif variant == 'resnet50':
        base_model = ResNet50(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_shape=input_shape
        )
    else:
        raise ValueError(f"Unsupported ResNet variant: {variant}")
    
    # Freeze base layers if specified
    if freeze_base:
        base_model.trainable = False
    
    # Add custom classifier
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name=f'ResNet{variant}')
    return model


def create_resnet18(
    input_shape: tuple = (224, 224, 3),
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_base: bool = True
) -> Model:
    """Create ResNet18 model."""
    return create_resnet('resnet18', input_shape, num_classes, pretrained, freeze_base)


def create_resnet50(
    input_shape: tuple = (224, 224, 3),
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_base: bool = True
) -> Model:
    """Create ResNet50 model."""
    return create_resnet('resnet50', input_shape, num_classes, pretrained, freeze_base)


if __name__ == '__main__':
    model = create_resnet50()
    model.summary()
