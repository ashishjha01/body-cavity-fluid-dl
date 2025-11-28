#!/bin/bash
# Dataset preparation script

echo "Preparing dataset for training..."

# Create directories
mkdir -p data/raw/benign data/raw/malignant
mkdir -p data/processed
mkdir -p data/tiles_labeled/benign data/tiles_labeled/malignant

echo "✅ Directories created"
echo "Please organize your images into:"
echo "  - data/raw/benign/ for benign images"
echo "  - data/raw/malignant/ for malignant images"

