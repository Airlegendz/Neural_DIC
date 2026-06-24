"""
Training script for Tensia (strain network)
Predicts strain independently using ground truth shear strain and shape
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import os
import sys
from datetime import datetime

# When stdout is piped (e.g. from GUI), disable tqdm to avoid pipe deadlock
_use_tqdm = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

from models import Tensia
from dataset import DICDataset, collate_fn


def create_dense_strain_field(strain, coordinates, mask, img_size):
    """
    Convert sparse strain field to dense strain field (single scatter, no Python loop).
    Args:
        strain: [B, N, C] sparse strain (e1, e2, gamma, sigma, optionally exx); C=4 or 5
        coordinates: [B, N, 2] grid coordinates
        mask: [B, N] valid points mask
        img_size: (H, W) target image size
    Returns:
        dense_strain: [B, C, H, W] dense strain field
    """
    B, N, C = strain.shape
    H, W = img_size
    device = strain.device
    stride_b = C * H * W
    stride_c = H * W

    idx_list, val_list = [], []
    for b in range(B):
        valid_mask = mask[b]
        if not valid_mask.any():
            continue
        valid_coords = coordinates[b][valid_mask]
        valid_strain = strain[b][valid_mask]
        x_coords = torch.clamp(valid_coords[:, 0].long(), 0, W - 1)
        y_coords = torch.clamp(valid_coords[:, 1].long(), 0, H - 1)
        base = b * stride_b
        for c in range(C):
            idx_list.append(base + c * stride_c + y_coords * W + x_coords)
            val_list.append(valid_strain[:, c])

    if not idx_list:
        return torch.zeros(B, C, H, W, device=device, dtype=strain.dtype)
    flat_idx = torch.cat(idx_list, dim=0)
    flat_val = torch.cat(val_list, dim=0)
    dense_strain = torch.zeros(B, C, H, W, device=device, dtype=strain.dtype)
    dense_strain.view(-1).scatter_(0, flat_idx, flat_val)
    return dense_strain


def train_tensia(
    data_root='Neural_DIC_Training_data',
    train_series=None,
    val_series=None,
    batch_size=4,
    num_epochs=100,
    learning_rate=1e-4,
    num_workers=4,
    device='cuda',
    save_dir='checkpoints/strain',
    resume_from=None,
    train_size=None,
    roi=None,
):
    """
    Train Tensia (strain network) model
    """
    # Auto-detect best device
    if device == 'auto' or device == 'cuda':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    
    # MPS-specific settings
    use_pin_memory = (device == 'cuda')  # MPS doesn't support pin_memory
    
    if device == 'mps':
        if 'PYTORCH_MPS_HIGH_WATERMARK_RATIO' not in os.environ:
            os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
        print("MPS memory optimization enabled")
    
    if train_size == 0:
        train_size = None
    if train_size is None and device == 'mps':
        train_size = 256
        print("Using train_size=256 on MPS to avoid OOM (use --train_size 0 for full resolution).")
    elif train_size is None and device == 'cpu':
        train_size = 256
        print("Using train_size=256 on CPU for faster training (use --train_size 0 for full resolution).")
    if train_size is not None:
        print(f"Training at {train_size}x{train_size} resolution.")
    
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Create datasets
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    roi_tuple = None
    if roi:
        parts = [int(x.strip()) for x in str(roi).split(',')]
        if len(parts) == 4:
            roi_tuple = tuple(parts)
            print(f"Using ROI: {roi_tuple}")
    train_dataset = DICDataset(
        data_root=data_root,
        series_names=train_series,
        transform=transform,
        target_fields=['e1', 'e2', 'gamma', 'sigma', 'exx'],
        roi=roi_tuple
    )
    
    val_dataset = None
    if val_series:
        val_dataset = DICDataset(
            data_root=data_root,
            series_names=val_series,
            transform=transform,
            target_fields=['e1', 'e2', 'gamma', 'sigma', 'exx'],
            roi=roi_tuple
        )
    
    persistent = num_workers > 0
    if device == 'cpu' and num_workers == 0:
        print("Tip: training will be slower with num_workers=0. Try --num_workers 2 if you don't see hangs.")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=use_pin_memory,
        persistent_workers=persistent,
    )

    val_loader = None
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=use_pin_memory,
            persistent_workers=persistent,
        )
    
    # Create model (5 channels: e1, e2, gamma, sigma, exx)
    model = Tensia(input_dim=2, output_dim=5)
    model = model.to(device)

    if hasattr(torch, 'compile') and device == 'cuda':
        try:
            model = torch.compile(model, mode='default')
            print("Model compiled with torch.compile for faster training.")
        except Exception as e:
            print(f"torch.compile skipped: {e}")
    
    # Loss function - weighted to emphasize shear strain (gamma)
    def weighted_mse_loss(pred, target, weights=None):
        if weights is None:
            # e1, e2, gamma, sigma, exx
            weights = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0], device=pred.device)
        weights = weights.view(1, -1, 1, 1)
        return torch.mean(weights * (pred - target) ** 2)
    
    criterion = weighted_mse_loss
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Resume from checkpoint if provided
    start_epoch = 0
    if resume_from and os.path.exists(resume_from):
        checkpoint = torch.load(resume_from)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', disable=not _use_tqdm)
        
        for batch_idx, batch in enumerate(train_pbar):
            # Get data
            # MPS doesn't support non_blocking transfers
            non_blocking = (device == 'cuda')
            ref_img = batch['reference_image'].to(device, non_blocking=non_blocking)  # [B, C, H, W]
            def_img = batch['deformed_image'].to(device, non_blocking=non_blocking)  # [B, C, H, W]
            strain_gt = batch['strain'].to(device, non_blocking=non_blocking)  # [B, N, 4]
            coordinates = batch['coordinates'].to(device, non_blocking=non_blocking)  # [B, N, 2]
            mask = batch['mask'].to(device, non_blocking=non_blocking)  # [B, N]
            
            # Resize for lower memory (especially on MPS)
            H_orig, W_orig = ref_img.shape[2], ref_img.shape[3]
            if train_size is not None:
                ref_img = F.interpolate(ref_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                def_img = F.interpolate(def_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                scale = coordinates.new_tensor([train_size / W_orig, train_size / H_orig])
                coordinates = coordinates * scale
            
            # Create image pair
            image_pair = torch.cat([
                ref_img.mean(dim=1, keepdim=True),
                def_img.mean(dim=1, keepdim=True)
            ], dim=1)  # [B, 2, H, W]
            
            # Convert sparse strain to dense strain field
            B, _, H, W = ref_img.shape
            dense_strain_gt = create_dense_strain_field(
                strain_gt, coordinates, mask, (H, W)
            )
            
            # Forward pass
            strain_pred = model(image_pair)  # [B, 4, H, W]
            
            # Resize prediction to match ground truth if needed
            if strain_pred.shape[2:] != dense_strain_gt.shape[2:]:
                strain_pred = F.interpolate(
                    strain_pred, size=dense_strain_gt.shape[2:],
                    mode='bilinear', align_corners=False
                )
            
            # Compute loss
            loss = criterion(strain_pred, dense_strain_gt)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / len(train_loader)
        print(f'Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}')
        
        # Validation
        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc='Validation', disable=not _use_tqdm):
                    non_blocking = (device == 'cuda')
                    ref_img = batch['reference_image'].to(device, non_blocking=non_blocking)
                    def_img = batch['deformed_image'].to(device, non_blocking=non_blocking)
                    strain_gt = batch['strain'].to(device, non_blocking=non_blocking)
                    coordinates = batch['coordinates'].to(device, non_blocking=non_blocking)
                    mask = batch['mask'].to(device, non_blocking=non_blocking)
                    
                    H_orig, W_orig = ref_img.shape[2], ref_img.shape[3]
                    if train_size is not None:
                        ref_img = F.interpolate(ref_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                        def_img = F.interpolate(def_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                        scale = coordinates.new_tensor([train_size / W_orig, train_size / H_orig])
                        coordinates = coordinates * scale
                    
                    image_pair = torch.cat([
                        ref_img.mean(dim=1, keepdim=True),
                        def_img.mean(dim=1, keepdim=True)
                    ], dim=1)
                    
                    B, _, H, W = ref_img.shape
                    dense_strain_gt = create_dense_strain_field(
                        strain_gt, coordinates, mask, (H, W)
                    )
                    
                    strain_pred = model(image_pair)
                    if strain_pred.shape[2:] != dense_strain_gt.shape[2:]:
                        strain_pred = F.interpolate(
                            strain_pred, size=dense_strain_gt.shape[2:],
                            mode='bilinear', align_corners=False
                        )
                    
                    loss = criterion(strain_pred, dense_strain_gt)
                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(val_loader)
            print(f'Epoch {epoch+1}: Val Loss = {avg_val_loss:.6f}')
            
            scheduler.step(avg_val_loss)
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': avg_val_loss,
                    'output_dim': 5,
                }, os.path.join(save_dir, 'best_model.pth'))
                print(f'Saved best model with val loss: {best_val_loss:.6f}')
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'output_dim': 5,
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print('Training completed!')


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Tensia (Strain Network)')
    parser.add_argument('--data_root', type=str, default='Neural_DIC_Training_data',
                       help='Root directory of training data')
    parser.add_argument('--train_series', type=str, nargs='+', default=None,
                       help='Training series names')
    parser.add_argument('--val_series', type=str, nargs='+', default=None,
                       help='Validation series names')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--device', type=str, default='auto', 
                       help='Device (auto/cuda/mps/cpu). auto detects best available')
    parser.add_argument('--save_dir', type=str, default='checkpoints/strain',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--train_size', type=int, default=None,
                       help='Resize images to this size (e.g. 256) for lower memory. Use 0 for full res.')
    parser.add_argument('--roi', type=str, default=None,
                       help='ROI as x1,y1,x2,y2 (e.g. 10,20,200,300) to crop images and coordinates')
    
    args = parser.parse_args()
    
    train_tensia(
        data_root=args.data_root,
        train_series=args.train_series,
        val_series=args.val_series,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        num_workers=args.num_workers,
        device=args.device,
        save_dir=args.save_dir,
        resume_from=args.resume,
        train_size=None if args.train_size == 0 else args.train_size,
        roi=args.roi,
    )
