"""
Data augmentation techniques for medical images.
"""
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from typing import Dict, Optional
import yaml


def create_augmentation_generator(config: Optional[Dict] = None) -> ImageDataGenerator:
    """
    Create data augmentation generator.
    
    Args:
        config: Augmentation configuration dictionary
    
    Returns:
        ImageDataGenerator with augmentation settings
    """
    if config is None:
        config = {
            'rotation_range': 20,
            'width_shift_range': 0.2,
            'height_shift_range': 0.2,
            'horizontal_flip': True,
            'vertical_flip': True,
            'zoom_range': 0.2,
            'brightness_range': [0.8, 1.2],
            'fill_mode': 'nearest'
        }
    
    return ImageDataGenerator(
        rotation_range=config.get('rotation_range', 20),
        width_shift_range=config.get('width_shift_range', 0.2),
        height_shift_range=config.get('height_shift_range', 0.2),
        horizontal_flip=config.get('horizontal_flip', True),
        vertical_flip=config.get('vertical_flip', True),
        zoom_range=config.get('zoom_range', 0.2),
        brightness_range=config.get('brightness_range', None),
        fill_mode=config.get('fill_mode', 'nearest')
    )


def load_augmentation_config(config_path: str) -> Dict:
    """
    Load augmentation configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
    
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config.get('augmentation', {})


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Data augmentation')
    parser.add_argument('--config', help='Augmentation config YAML file')
    parser.add_argument('--input_dir', required=True, help='Input directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    
    args = parser.parse_args()
    
    if args.config:
        aug_config = load_augmentation_config(args.config)
    else:
        aug_config = None
    
    generator = create_augmentation_generator(aug_config)
    # Apply augmentation to images in input_dir and save to output_dir

