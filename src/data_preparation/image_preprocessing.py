"""
Image preprocessing functions for body cavity fluid cytology images.
"""
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional
import os


class ImagePreprocessor:
    """
    Image preprocessing class for medical images.
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        augment: bool = False
    ):
        """
        Initialize image preprocessor.
        
        Args:
            target_size: Target image size (height, width)
            normalize: Whether to normalize pixel values
            augment: Whether to apply augmentation
        """
        self.target_size = target_size
        self.normalize = normalize
        self.augment = augment
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess a single image.
        
        Args:
            image: Input image as numpy array
        
        Returns:
            Preprocessed image
        """
        # Resize
        image = cv2.resize(image, self.target_size)
        
        # Normalize
        if self.normalize:
            image = image.astype(np.float32) / 255.0
        
        return image
    
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load image from file path.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Image as numpy array
        """
        image = Image.open(image_path).convert('RGB')
        return np.array(image)


def preprocess_directory(
    input_dir: str,
    output_dir: str,
    target_size: Tuple[int, int] = (224, 224),
    normalize: bool = True
):
    """
    Preprocess all images in a directory.
    
    Args:
        input_dir: Input directory path
        output_dir: Output directory path
        target_size: Target image size
        normalize: Whether to normalize
    """
    os.makedirs(output_dir, exist_ok=True)
    preprocessor = ImagePreprocessor(target_size=target_size, normalize=normalize)
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            
            try:
                image = preprocessor.load_image(input_path)
                processed = preprocessor.preprocess(image)
                Image.fromarray((processed * 255).astype(np.uint8)).save(output_path)
            except Exception as e:
                print(f"Error processing {filename}: {e}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess images')
    parser.add_argument('--input_dir', required=True, help='Input directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--target_size', type=int, nargs=2, default=[224, 224])
    parser.add_argument('--normalize', action='store_true')
    
    args = parser.parse_args()
    preprocess_directory(
        args.input_dir,
        args.output_dir,
        tuple(args.target_size),
        args.normalize
    )

