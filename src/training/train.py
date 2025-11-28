"""
Training script for body cavity fluid cytology classification models.
Uses PyTorch and timm library.
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import timm
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_preparation.dataset_split import find_images_recursive
from utils.dataset import TileDataset, get_transforms


def compute_metrics(y_true, y_pred, y_prob):
    """Compute classification metrics including sensitivity and specificity"""
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    
    # Calculate confusion matrix for sensitivity and specificity
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        TN, FP, FN, TP = cm.ravel()
        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    else:
        sensitivity = rec
        specificity = 0.0
        if len(cm) > 0:
            if len(y_true) == sum(y_true):
                specificity = 0.0
            elif sum(y_true) == 0:
                specificity = 1.0
    
    return acc, prec, rec, f1, auc, sensitivity, specificity, cm


def main(args):
    print(f"\n{'='*60}")
    print("Training Model for Benign/Malignant Classification")
    print(f"{'='*60}\n")
    
    # Load image files
    benign_dir = args.benign_dir if args.benign_dir else "data/tiles_labeled/benign"
    malign_dir = args.malignant_dir if args.malignant_dir else "data/tiles_labeled/malignant"
    
    benign = find_images_recursive(benign_dir)
    malig = find_images_recursive(malign_dir)
    
    files = benign + malig
    labels = [0] * len(benign) + [1] * len(malig)
    
    print(f"✅ Found {len(benign)} benign tiles")
    print(f"✅ Found {len(malig)} malignant tiles")
    print(f"✅ Total: {len(files)} tiles\n")
    
    # Split data (8:1:1 ratio)
    tr_f, temp_f, tr_l, temp_l = train_test_split(
        files, labels, test_size=0.2, stratify=labels, random_state=args.seed
    )
    va_f, te_f, va_l, te_l = train_test_split(
        temp_f, temp_l, test_size=0.5, stratify=temp_l, random_state=args.seed
    )
    
    print(f"✅ Training: {len(tr_f)} tiles (80.0%)")
    print(f"✅ Validation: {len(va_f)} tiles (10.0%)")
    print(f"✅ Test: {len(te_f)} tiles (10.0%)\n")
    
    # Create datasets
    tr_ds = TileDataset(tr_f, tr_l, get_transforms(True, args.img_size))
    va_ds = TileDataset(va_f, va_l, get_transforms(False, args.img_size))
    te_ds = TileDataset(te_f, te_l, get_transforms(False, args.img_size))
    
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, 
                      num_workers=args.num_workers, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, 
                      num_workers=args.num_workers, pin_memory=True)
    te_dl = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, 
                      num_workers=args.num_workers, pin_memory=True)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    # Create model
    print(f"Creating model: {args.arch}")
    model = timm.create_model(args.arch, pretrained=True, num_classes=2).to(device)
    print(f"✅ Model created\n")
    
    # Loss and optimizer
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = None
    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=0.5, patience=3
        )
    
    # Training loop
    best_f1 = 0.0
    print(f"Starting training for {args.epochs} epochs...")
    print(f"{'='*60}\n")
    
    for epoch in range(1, args.epochs + 1):
        # Training phase
        model.train()
        train_losses = []
        for imgs, labs in tqdm(tr_dl, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            imgs = imgs.to(device)
            labs = torch.tensor(labs, dtype=torch.long, device=device)
            
            opt.zero_grad()
            out = model(imgs)
            loss = crit(out, labs)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        
        # Validation phase
        model.eval()
        y_true, y_pred, y_prob = [], [], []
        with torch.no_grad():
            for imgs, labs in tqdm(va_dl, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                imgs = imgs.to(device)
                labs = torch.tensor(labs, dtype=torch.long, device=device)
                
                out = model(imgs)
                prob = torch.softmax(out, dim=1)
                y_true.extend(labs.cpu().numpy())
                y_pred.extend(prob.argmax(1).cpu().numpy())
                y_prob.extend(prob[:, 1].cpu().numpy())
        
        # Calculate metrics
        acc, prec, rec, f1, auc, sens, spec, cm = compute_metrics(
            np.array(y_true), np.array(y_pred), np.array(y_prob)
        )
        
        print(f"\nEpoch {epoch} Validation:")
        print(f"  Accuracy:    {acc:.4f}")
        print(f"  Precision:   {prec:.4f}")
        print(f"  Recall:      {rec:.4f}")
        print(f"  F1-Score:    {f1:.4f}")
        print(f"  Sensitivity: {sens:.4f}")
        print(f"  Specificity: {spec:.4f}")
        print(f"  AUC-ROC:     {auc:.4f}\n")
        
        # Save best model
        if f1 > best_f1:
            best_f1 = f1
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"✅ New best model saved! (F1: {f1:.4f})\n")
        
        # Update learning rate
        if scheduler:
            scheduler.step(f1)
    
    print("Training completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train classification model')
    parser.add_argument('--arch', default='efficientnet_b0', help='Model architecture (timm)')
    parser.add_argument('--img-size', type=int, default=512, help='Image size')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--num-workers', type=int, default=2, help='Data loader workers')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--scheduler', action='store_true', help='Use LR scheduler')
    parser.add_argument('--early-stop', type=int, default=0, help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--benign-dir', help='Benign tiles directory')
    parser.add_argument('--malignant-dir', help='Malignant tiles directory')
    parser.add_argument('--output', default='models/ICMR_STS2024_BodyCavityFluid_Classifier.pth')
    
    args = parser.parse_args()
    main(args)
