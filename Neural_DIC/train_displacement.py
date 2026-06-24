"""
Training script for Shiftia (RAFT-inspired displacement network)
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

from models import Shiftia
from dataset import DICDataset, collate_fn


def create_dense_flow_field(displacement, coordinates, mask, img_size):
    """
    Convert sparse displacement field to dense flow field (single scatter, no Python assignment loop).
    Args:
        displacement: [B, N, 2] sparse displacement
        coordinates: [B, N, 2] grid coordinates
        mask: [B, N] valid points mask
        img_size: (H, W) target image size
    Returns:
        dense_flow: [B, 2, H, W] dense flow field
    """
    B, N, _ = displacement.shape
    H, W = img_size
    device = displacement.device
    stride_b = 2 * H * W
    stride_c = H * W

    idx_list, val_list = [], []
    for b in range(B):
        valid_mask = mask[b]
        if not valid_mask.any():
            continue
        valid_coords = coordinates[b][valid_mask]
        valid_disp = displacement[b][valid_mask]
        x_coords = torch.clamp(valid_coords[:, 0].long(), 0, W - 1)
        y_coords = torch.clamp(valid_coords[:, 1].long(), 0, H - 1)
        base = b * stride_b
        idx_list.append(base + 0 * stride_c + y_coords * W + x_coords)
        idx_list.append(base + 1 * stride_c + y_coords * W + x_coords)
        val_list.append(valid_disp[:, 0])
        val_list.append(valid_disp[:, 1])

    if not idx_list:
        return torch.zeros(B, 2, H, W, device=device, dtype=displacement.dtype)
    flat_idx = torch.cat(idx_list, dim=0)
    flat_val = torch.cat(val_list, dim=0)
    dense_flow = torch.zeros(B, 2, H, W, device=device, dtype=displacement.dtype)
    dense_flow.view(-1).scatter_(0, flat_idx, flat_val)
    return dense_flow


def create_dense_scalar_field(values, coordinates, mask, img_size):
    """
    Convert sparse scalar field to dense [B, 1, H, W].
    values: [B, N], coordinates: [B, N, 2], mask: [B, N], img_size: (H, W).
    """
    B, N = values.shape
    H, W = img_size
    device = values.device
    dense = torch.zeros(B, 1, H, W, device=device, dtype=values.dtype)
    for b in range(B):
        valid = mask[b]
        if not valid.any():
            continue
        x = torch.clamp(coordinates[b, valid, 0].long(), 0, W - 1)
        y = torch.clamp(coordinates[b, valid, 1].long(), 0, H - 1)
        dense[b, 0, y, x] = values[b, valid]
    return dense


def train_shiftia(
    data_root='Neural_DIC_Training_data',
    train_series=None,
    val_series=None,
    batch_size=4,
    num_epochs=100,
    learning_rate=1e-4,
    num_workers=4,
    device='cuda',
    save_dir='checkpoints/displacement',
    resume_from=None,
    num_iterations=6,
    train_size=None,
    roi=None,
):
    """
    Train Shiftia (displacement network) model
    """
    # Auto-detect best device
    if device == 'auto' or device == 'cuda':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            # For small batches, CPU is often faster than MPS due to overhead
            if batch_size <= 2:
                print("Warning: Small batch size detected. MPS has high overhead for batch_size <= 2.")
                print("Consider using --device cpu for better performance with small batches.")
                print("Or increase batch_size to 4+ for better MPS performance.")
            device = 'mps'
        else:
            device = 'cpu'
    
    # MPS-specific settings
    use_pin_memory = (device == 'cuda')  # MPS doesn't support pin_memory
    
    # MPS memory optimization
    if device == 'mps':
        # Set MPS memory limit to avoid crashes
        if 'PYTORCH_MPS_HIGH_WATERMARK_RATIO' not in os.environ:
            os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'  # Allow more memory usage
        print("MPS memory optimization enabled")
    
    # Smaller input size = much faster (especially on CPU). Default 256 for CPU, full res for GPU.
    if train_size is None and device == 'cpu':
        train_size = 256
        print("Using train_size=256 on CPU for faster training (use --train_size 0 for full resolution).")
    elif train_size == 0:
        train_size = None
    if train_size is not None:
        print(f"Training at {train_size}x{train_size} resolution.")

    print(f"Using device: {device}")
    if device == 'mps' and batch_size <= 2:
        print("Note: MPS performance is best with batch_size >= 4. Consider using CPU for small batches.")
    if device == 'mps' and batch_size >= 4:
        print("Note: Large batch size on MPS. If you get out-of-memory errors, reduce batch_size to 2 or use CPU.")
    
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
        target_fields=['u', 'v', 'exx'],
        roi=roi_tuple
    )
    
    val_dataset = None
    if val_series:
        val_dataset = DICDataset(
            data_root=data_root,
            series_names=val_series,
            transform=transform,
            target_fields=['u', 'v', 'exx'],
            roi=roi_tuple
        )
    
    # Respect user's num_workers (avoid forcing 2 on CPU which can hang on some systems)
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
    
    # Create model (fewer iterations by default for faster training)
    # Use smaller hidden_dim on CPU for much faster training; 128 on CUDA/MPS
    hidden_dim = 64 if device == 'cpu' else 128
    model = Shiftia(num_iterations=num_iterations, hidden_dim=hidden_dim)
    model = model.to(device)

    # torch.compile only on CUDA (on CPU it can sit for many minutes with low CPU use and look stuck)
    if hasattr(torch, 'compile') and device == 'cuda':
        try:
            model = torch.compile(model, mode='default')
            print("Model compiled with torch.compile for faster training.")
        except Exception as e:
            print(f"torch.compile skipped: {e}")

    # MPS optimization: Warmup to compile kernels (first iteration is slow)
    # Use smaller dummy input to avoid memory issues during warmup
    if device == 'mps' and batch_size >= 2:
        print("Warming up MPS (compiling kernels, this may take a moment)...")
        model.eval()
        with torch.no_grad():
            # Use smaller dummy input for warmup to save memory
            warmup_batch = min(batch_size, 2)  # Use smaller batch for warmup
            dummy_input = torch.zeros(warmup_batch, 2, 128, 128, device=device)
            try:
                _ = model(dummy_input)
                print("MPS warmup complete.")
            except Exception as e:
                print(f"MPS warmup skipped due to: {e}")
                if "out of memory" in str(e).lower():
                    print("Consider reducing batch_size or using CPU instead.")
        model.train()
    
    # Loss function
    criterion = nn.MSELoss()
    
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
            displacement_gt = batch['displacement'].to(device, non_blocking=non_blocking)  # [B, N, 2]
            coordinates = batch['coordinates'].to(device, non_blocking=non_blocking)  # [B, N, 2]
            mask = batch['mask'].to(device, non_blocking=non_blocking)  # [B, N]

            # Resize to train_size for much faster training (especially on CPU)
            H_orig, W_orig = ref_img.shape[2], ref_img.shape[3]
            if train_size is not None:
                ref_img = F.interpolate(ref_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                def_img = F.interpolate(def_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
            
            # Create image pair (concatenate along channel dimension)
            image_pair = torch.cat([ref_img.mean(dim=1, keepdim=True), 
                                   def_img.mean(dim=1, keepdim=True)], dim=1)  # [B, 2, H, W]
            
            # Forward pass
            flow_predictions, final_flow, exxsh = model(image_pair)
            
            # Use model output resolution for loss; scale coords/displacement from original image to model grid
            B, _, H_pred, W_pred = final_flow.shape
            scale_w = W_pred / W_orig
            scale_h = H_pred / H_orig
            coords_scaled = coordinates * coordinates.new_tensor([scale_w, scale_h])
            disp_scaled = displacement_gt * displacement_gt.new_tensor([scale_w, scale_h])
            
            # Create ground truth at model resolution (much faster)
            dense_flow_gt = create_dense_flow_field(
                disp_scaled, coords_scaled, mask, (H_pred, W_pred)
            )
            
            # Loss: displacement + exxsh (exx from Shiftia)
            loss = criterion(final_flow, dense_flow_gt)
            if 'exx' in batch['targets']:
                exx_gt = batch['targets']['exx'].to(device, non_blocking=non_blocking)
                dense_exx_gt = create_dense_scalar_field(
                    exx_gt, coords_scaled, mask, (H_pred, W_pred)
                )
                loss = loss + 0.5 * criterion(exxsh, dense_exx_gt)
            
            # Skip intermediate loss for speed (can re-enable if needed)
            # Optional: Add loss on intermediate predictions (disabled for speed)
            # if len(flow_predictions) > 0:
            #     for pred_flow in flow_predictions[-3:]:  # Last 3 iterations
            #         # Upsample intermediate predictions
            #         if pred_flow.shape[2:] != dense_flow_gt.shape[2:]:
            #             pred_flow = F.interpolate(
            #                 pred_flow, size=dense_flow_gt.shape[2:],
            #                 mode='bilinear', align_corners=False
            #             )
            #         loss += 0.1 * criterion(pred_flow, dense_flow_gt)
            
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
                    displacement_gt = batch['displacement'].to(device, non_blocking=non_blocking)
                    coordinates = batch['coordinates'].to(device, non_blocking=non_blocking)
                    mask = batch['mask'].to(device, non_blocking=non_blocking)

                    H_orig, W_orig = ref_img.shape[2], ref_img.shape[3]
                    if train_size is not None:
                        ref_img = F.interpolate(ref_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                        def_img = F.interpolate(def_img, size=(train_size, train_size), mode='bilinear', align_corners=False)
                    
                    image_pair = torch.cat([
                        ref_img.mean(dim=1, keepdim=True),
                        def_img.mean(dim=1, keepdim=True)
                    ], dim=1)
                    
                    _, final_flow, exxsh = model(image_pair)
                    # Val: ground truth at same resolution as model output
                    H_pred, W_pred = final_flow.shape[2], final_flow.shape[3]
                    scale_w = W_pred / W_orig
                    scale_h = H_pred / H_orig
                    coords_scaled = coordinates * coordinates.new_tensor([scale_w, scale_h])
                    disp_scaled = displacement_gt * displacement_gt.new_tensor([scale_w, scale_h])
                    dense_flow_gt = create_dense_flow_field(disp_scaled, coords_scaled, mask, (H_pred, W_pred))
                    loss = criterion(final_flow, dense_flow_gt)
                    if 'exx' in batch['targets']:
                        exx_gt = batch['targets']['exx'].to(device, non_blocking=non_blocking)
                        dense_exx_gt = create_dense_scalar_field(
                            exx_gt, coords_scaled, mask, (H_pred, W_pred)
                        )
                        loss = loss + 0.5 * criterion(exxsh, dense_exx_gt)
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
                    'hidden_dim': hidden_dim,
                    'num_iterations': num_iterations,
                }, os.path.join(save_dir, 'best_model.pth'))
                print(f'Saved best model with val loss: {best_val_loss:.6f}')
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'hidden_dim': hidden_dim,
                'num_iterations': num_iterations,
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print('Training completed!')


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Shiftia (Displacement Network)')
    parser.add_argument('--data_root', type=str, default='Neural_DIC_Training_data',
                       help='Root directory of training data')
    parser.add_argument('--train_series', type=str, nargs='+', default=None,
                       help='Training series names (e.g., MID C TOP AS)')
    parser.add_argument('--val_series', type=str, nargs='+', default=None,
                       help='Validation series names')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--device', type=str, default='auto', 
                       help='Device (auto/cuda/mps/cpu). auto detects best available')
    parser.add_argument('--save_dir', type=str, default='checkpoints/displacement',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--iters', type=int, default=6,
                       help='Number of RAFT refinement iterations (fewer = faster)')
    parser.add_argument('--train_size', type=int, default=None,
                       help='Resize images to this size for training (default: 256 on CPU, full res on GPU). Use 0 for full res on CPU.')
    parser.add_argument('--roi', type=str, default=None,
                       help='ROI as x1,y1,x2,y2 (e.g. 10,20,200,300) to crop images and coordinates')
    
    args = parser.parse_args()
    
    train_shiftia(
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
        num_iterations=args.iters,
        train_size=None if args.train_size == 0 else args.train_size,
        roi=args.roi,
    )
