#!/bin/bash
# Download pretrained model weights

echo "Downloading pretrained model weights..."

# Create directory
mkdir -p models/pretrained

# Note: Pretrained weights are automatically downloaded by Keras/TensorFlow
# when creating models with pretrained=True
# This script can be used to download additional weights if needed

echo "✅ Pretrained weights will be downloaded automatically during model creation"
echo "   Set pretrained=True when creating models to download ImageNet weights"

