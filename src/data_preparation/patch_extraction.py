"""
Whole Slide Image (WSI) patch extraction module.
"""
import openslide
import numpy as np
from PIL import Image
import os
from typing import Optional, Tuple, List
import json


def extract_patches_from_wsi(
    wsi_path: str,
    output_dir: str,
    patch_size: int = 1024,
    magnification: str = '40x',
    overlap: int = 0,
    annotation_file: Optional[str] = None
) -> List[str]:
    """
    Extract patches from a whole slide image.
    
    Args:
        wsi_path: Path to WSI file
        output_dir: Output directory for patches
        patch_size: Size of patches in pixels
        magnification: Magnification level (e.g., '40x', '20x')
        overlap: Overlap between patches in pixels
        annotation_file: Optional annotation file (GeoJSON)
    
    Returns:
        List of extracted patch file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Open WSI
    slide = openslide.OpenSlide(wsi_path)
    
    # Get dimensions
    level = 0
    width, height = slide.level_dimensions[level]
    
    # Extract patches
    patch_paths = []
    patch_idx = 0
    
    for y in range(0, height, patch_size - overlap):
        for x in range(0, width, patch_size - overlap):
            # Extract patch
            patch = slide.read_region((x, y), level, (patch_size, patch_size))
            patch = patch.convert('RGB')
            
            # Save patch
            patch_filename = f"patch_{patch_idx:06d}_{x}_{y}.png"
            patch_path = os.path.join(output_dir, patch_filename)
            patch.save(patch_path)
            patch_paths.append(patch_path)
            
            patch_idx += 1
    
    slide.close()
    return patch_paths


def extract_patches_with_annotations(
    wsi_path: str,
    annotation_file: str,
    output_dir: str,
    patch_size: int = 1024
) -> List[str]:
    """
    Extract patches based on annotations.
    
    Args:
        wsi_path: Path to WSI file
        annotation_file: Path to GeoJSON annotation file
        output_dir: Output directory
        patch_size: Patch size
    
    Returns:
        List of extracted patch paths
    """
    # Load annotations
    with open(annotation_file, 'r') as f:
        annotations = json.load(f)
    
    # Extract patches at annotated regions
    patch_paths = []
    # Implementation for annotation-based extraction
    
    return patch_paths


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract patches from WSI')
    parser.add_argument('--input_dir', required=True, help='Input WSI directory')
    parser.add_argument('--output_dir', required=True, help='Output patches directory')
    parser.add_argument('--patch_size', type=int, default=1024)
    parser.add_argument('--magnification', default='40x')
    parser.add_argument('--annotation_dir', help='Annotation directory')
    
    args = parser.parse_args()
    
    for wsi_file in os.listdir(args.input_dir):
        if wsi_file.lower().endswith(('.svs', '.ndpi', '.mrxs', '.tif')):
            wsi_path = os.path.join(args.input_dir, wsi_file)
            output_subdir = os.path.join(args.output_dir, os.path.splitext(wsi_file)[0])
            
            annotation_file = None
            if args.annotation_dir:
                annotation_file = os.path.join(
                    args.annotation_dir,
                    os.path.splitext(wsi_file)[0] + '.geojson'
                )
            
            extract_patches_from_wsi(
                wsi_path,
                output_subdir,
                args.patch_size,
                args.magnification,
                annotation_file=annotation_file
            )

