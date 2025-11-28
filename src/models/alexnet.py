"""
AlexNet model implementation for body cavity fluid cytology.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model


def create_alexnet(
    input_shape: tuple = (227, 227, 3),
    num_classes: int = 2,
    pretrained: bool = False
) -> Model:
    """
    Create AlexNet model.
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights (not available for AlexNet)
    
    Returns:
        Keras Model
    """
    inputs = keras.Input(shape=input_shape)
    
    # Layer 1: Conv + ReLU + MaxPool
    x = layers.Conv2D(96, (11, 11), strides=4, padding='valid', activation='relu')(inputs)
    x = layers.MaxPooling2D((3, 3), strides=2)(x)
    x = layers.BatchNormalization()(x)
    
    # Layer 2: Conv + ReLU + MaxPool
    x = layers.Conv2D(256, (5, 5), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=2)(x)
    x = layers.BatchNormalization()(x)
    
    # Layer 3: Conv + ReLU
    x = layers.Conv2D(384, (3, 3), padding='same', activation='relu')(x)
    
    # Layer 4: Conv + ReLU
    x = layers.Conv2D(384, (3, 3), padding='same', activation='relu')(x)
    
    # Layer 5: Conv + ReLU + MaxPool
    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=2)(x)
    
    # Flatten
    x = layers.Flatten()(x)
    
    # Fully connected layers
    x = layers.Dense(4096, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(4096, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='AlexNet')
    return model


if __name__ == '__main__':
    model = create_alexnet()
    model.summary()

