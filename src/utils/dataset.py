"""
Dataset class for tile images using albumentations.
"""
import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transforms(train=True, size=512):
    """
    Get data augmentation transforms.
    
    Args:
        train: Whether this is for training (augmentation) or validation/test
        size: Target image size
    
    Returns:
        Albumentations transform pipeline
    """
    if train:
        return A.Compose([
            A.RandomResizedCrop(size=(size, size), scale=(0.8, 1.0)),
            A.HorizontalFlip(),
            A.VerticalFlip(),
            A.Rotate(limit=20),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.Normalize(),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=size, width=size),
            A.Normalize(),
            ToTensorV2()
        ])


class TileDataset(Dataset):
    """
    Dataset class for tile images.
    """
    
    def __init__(self, files, labels, transforms):
        """
        Initialize dataset.
        
        Args:
            files: List of image file paths
            labels: List of labels (0=benign, 1=malignant)
            transforms: Albumentations transform pipeline
        """
        self.files = files
        self.labels = labels
        self.transforms = transforms
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        """
        Get item by index.
        
        Args:
            idx: Index
        
        Returns:
            Tuple of (image_tensor, label)
        """
        try:
            img = np.array(Image.open(self.files[idx]).convert('RGB'))
            img = self.transforms(image=img)['image']
            return img, self.labels[idx]
        except Exception as e:
            # Return black image if file is corrupted
            print(f"Error loading {self.files[idx]}: {e}")
            img = np.zeros((512, 512, 3), dtype=np.uint8)
            img = self.transforms(image=img)['image']
            return img, self.labels[idx]

