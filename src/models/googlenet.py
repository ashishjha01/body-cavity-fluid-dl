"""
GoogLeNet (Inception) model implementation for body cavity fluid cytology.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras import layers, Model


def create_googlenet(
    input_shape: tuple = (224, 224, 3),
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_base: bool = True
) -> Model:
    """
    Create GoogLeNet (InceptionV3) model with transfer learning.
    
    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        pretrained: Whether to use pretrained ImageNet weights
        freeze_base: Whether to freeze base layers
    
    Returns:
        Keras Model
    """
    # Load pretrained InceptionV3
    base_model = InceptionV3(
        weights='imagenet' if pretrained else None,
        include_top=False,
        input_shape=input_shape
    )
    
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
    
    model = Model(inputs=inputs, outputs=outputs, name='GoogLeNet')
    return model


if __name__ == '__main__':
    model = create_googlenet()
    model.summary()

