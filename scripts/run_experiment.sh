#!/bin/bash
# Full experiment pipeline script

echo "=========================================="
echo "Body Cavity Fluid DL - Full Experiment"
echo "=========================================="
echo ""

# Configuration
MODEL="resnet50"
DATA_DIR="data"
EPOCHS=50
BATCH_SIZE=32
LEARNING_RATE=0.001

echo "Step 1: Data Preparation"
echo "------------------------"
# Run data preparation scripts
# python src/data_preparation/patch_extraction.py --input_dir data/raw --output_dir data/processed
# python src/data_preparation/dataset_split.py --input_dir data/processed --output_dir data/

echo "Step 2: Model Training"
echo "----------------------"
python src/training/train.py \
    --model $MODEL \
    --data_dir $DATA_DIR \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --output_dir models/trained/$MODEL

echo ""
echo "Step 3: Model Evaluation"
echo "------------------------"
python src/evaluation/metrics.py \
    --model_path models/trained/$MODEL/best_model.h5 \
    --test_dir $DATA_DIR/test \
    --output_dir results/

echo ""
echo "✅ Experiment completed!"

