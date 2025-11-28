# Models Directory

This directory contains model-related files.

## Structure

```
models/
├── pretrained/          # Pre-trained model weights (ImageNet)
├── trained/             # Your trained models (not in git)
└── checkpoints/         # Training checkpoints (not in git)
```

## Model Files

### Included in Repository
- Model architecture code (in `src/models/`)
- Training scripts (in `src/training/`)
- Configuration files (in `configs/`)

### NOT Included in Repository
- Trained model weights (.pth files) - Too large for GitHub
- Checkpoint files - Generated during training
- Pre-trained weights - Download separately

## Downloading Models

### Option 1: Train Your Own
```bash
python src/training/train.py --model efficientnet_b0 --epochs 20
```

### Option 2: Download from Releases
Check GitHub Releases for pre-trained models.

### Option 3: Download from Cloud Storage
Models are available on Google Drive (link in main README).

## Model File Sizes

- EfficientNet-B0: ~15-20 MB
- ResNet18: ~45-50 MB
- ResNet50: ~100-150 MB

## Usage

After downloading or training, place model files in `models/trained/`:

```bash
models/trained/
├── efficientnet_b0_best.pth
├── resnet18_best.pth
└── resnet50_best.pth
```

Then load models using:
```python
from src.models.model_factory import load_model

model = load_model('models/trained/efficientnet_b0_best.pth')
```

