# Installation Guide

Detailed installation instructions for the Deep Learning System for Body Cavity Fluid Cytology.

## System Requirements

- Operating System: Linux, macOS, or Windows
- Python: 3.8 or higher
- GPU: NVIDIA GPU with CUDA support (recommended)
- RAM: Minimum 8GB, 16GB+ recommended
- Storage: 50GB+ free space for datasets

## Step-by-Step Installation

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/body-cavity-fluid-dl.git
cd body-cavity-fluid-dl
```

### 2. Create Virtual Environment

**Using conda (recommended):**
```bash
conda create -n bodycavity python=3.8
conda activate bodycavity
```

**Using venv:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install CUDA (for GPU support)

Follow NVIDIA's CUDA installation guide for your system:
- CUDA 11.2 or higher
- cuDNN 8.1 or higher

### 5. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Troubleshooting

See the main README.md for common issues and solutions.

