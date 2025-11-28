"""
Dataset splitting utilities - aligned with actual implementation.
"""
import os
from typing import List


def find_images_recursive(directory: str) -> List[str]:
    """
    Find all image files recursively in a directory.
    Matches actual implementation in train.py.
    
    Args:
        directory: Directory to search
    
    Returns:
        List of image file paths
    """
    image_files = []
    extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.PNG', '.JPG', '.JPEG', '.TIF', '.TIFF')
    
    if not os.path.isdir(directory):
        return image_files
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(extensions):
                image_files.append(os.path.join(root, file))
    
    return image_files
