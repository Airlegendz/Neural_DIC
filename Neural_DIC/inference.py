"""
Inference script for DIC models
"""

import os
import torch
import argparse
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import transforms
import numpy as np

from models import Shiftia, Tensia


def run_inference(
    ref_img_path,
    def_img_path,
    displacement_checkpoint=None,
    strain_checkpoint=None,
    device='cuda',
    output_dir='outputs',
    frame_id=None,
    displacement_iters=None,
    displacement_hidden_dim=None,
    roi=None,
    infer_size=256,
    output_stride=1,
):
    """
    Run inference on an image pair.
    Output: output_dir/csv/{frame_id}.csv and output_dir/npy/{frame_id}.npy (no PNG).
    infer_size: resize images to this before inference (smaller = faster, fewer points). 0 = full res.
    output_stride: subsample output grid (1=all points, 2=every 2nd, 4=every 4th). Reduces CSV/NPY size.
    """
    if frame_id is None:
        frame_id = os.path.splitext(os.path.basename(def_img_path))[0]
    csv_dir = os.path.join(output_dir, 'csv')
    npy_dir = os.path.join(output_dir, 'npy')
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(npy_dir, exist_ok=True)
    
    # Auto-detect best device
    if device == 'auto' or device == 'cuda':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    
    print(f"Using device: {device}")
    
    # Load images
    ref_img = Image.open(ref_img_path).convert('RGB')
    def_img = Image.open(def_img_path).convert('RGB')
    
    # Apply ROI crop if specified
    if roi is not None and len(roi) == 4:
        x1, y1, x2, y2 = roi
        ref_img = ref_img.crop((x1, y1, x2, y2))
        def_img = def_img.crop((x1, y1, x2, y2))
    
    # Resize for faster inference (smaller = faster, fewer points)
    if infer_size and infer_size > 0:
        ref_img = ref_img.resize((infer_size, infer_size), Image.Resampling.BILINEAR)
        def_img = def_img.resize((infer_size, infer_size), Image.Resampling.BILINEAR)
        print(f"Inference at {infer_size}x{infer_size} (use infer_size=0 for full res)")
    
    # Transform
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    ref_tensor = transform(ref_img).unsqueeze(0).to(device)
    def_tensor = transform(def_img).unsqueeze(0).to(device)

    # Track original image size (after ROI crop, before infer_size resize)
    H_orig, W_orig = ref_tensor.shape[2], ref_tensor.shape[3]

    # Create image pair
    image_pair = torch.cat([
        ref_tensor.mean(dim=1, keepdim=True),
        def_tensor.mean(dim=1, keepdim=True)
    ], dim=1)

    results = {}

    # Load and run displacement model
    if displacement_checkpoint:
        print(f"Loading displacement model (Shiftia) from {displacement_checkpoint}")
        try:
            checkpoint = torch.load(displacement_checkpoint, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(displacement_checkpoint, map_location=device)
        # Use config from checkpoint if saved; fewer iters = faster inference (default 2)
        num_iters = displacement_iters if displacement_iters is not None else checkpoint.get('num_iterations', 2)
        hidden_dim = displacement_hidden_dim if displacement_hidden_dim is not None else checkpoint.get('hidden_dim', 128)
        displacement_model = Shiftia(num_iterations=num_iters, hidden_dim=hidden_dim)
        displacement_model.load_state_dict(checkpoint['model_state_dict'])
        displacement_model = displacement_model.to(device)
        displacement_model.eval()

        with torch.no_grad():
            _, displacement, exxsh = displacement_model(image_pair)

        # Rescale displacement from model-output-pixel units to original-image-pixel units.
        # Training scales GT by (output_res / orig_res), so we invert that here.
        _, _, H_pred, W_pred = displacement.shape
        displacement[:, 0] *= W_orig / W_pred
        displacement[:, 1] *= H_orig / H_pred

        results['displacement'] = displacement[0].cpu()
        results['exxsh'] = exxsh[0].cpu()
        print(f"Displacement shape: {displacement[0].shape}")
    
    # Load and run strain model
    if strain_checkpoint:
        print(f"Loading strain model (Tensia) from {strain_checkpoint}")
        checkpoint = torch.load(strain_checkpoint, map_location=device)
        strain_output_dim = checkpoint.get('output_dim', 4)  # 4 or 5 (with exx)
        strain_model = Tensia(input_dim=2, output_dim=strain_output_dim)
        strain_model.load_state_dict(checkpoint['model_state_dict'])
        strain_model = strain_model.to(device)
        strain_model.eval()
        
        with torch.no_grad():
            strain = strain_model(image_pair)
        
        results['strain'] = strain[0].cpu()
        print(f"Strain shape: {strain[0].shape}")
    
    # Save combined NPY (one file per frame), optionally subsampled
    stride = max(1, int(output_stride))
    npy_data = {}
    if 'displacement' in results:
        arr = results['displacement'].numpy()
        if stride > 1:
            arr = arr[:, ::stride, ::stride]
        npy_data['displacement'] = arr
    if 'exxsh' in results:
        arr = results['exxsh'].numpy()
        if arr.ndim == 3:
            arr = arr[0]  # [1,H,W] -> [H,W]
        if stride > 1:
            arr = arr[::stride, ::stride]
        npy_data['exxsh'] = arr
    if 'strain' in results:
        arr = results['strain'].numpy()
        if stride > 1:
            arr = arr[:, ::stride, ::stride]
        npy_data['strain'] = arr
    if npy_data:
        np.save(os.path.join(npy_dir, f'{frame_id}.npy'), npy_data)
    
    # Compute coordinate scale factors so CSV x_c/y_c map to original image pixels
    disp = results.get('displacement')
    strain = results.get('strain')
    exxsh = results.get('exxsh')
    disp_np = disp.numpy() if disp is not None else None
    strain_np = strain.numpy() if strain is not None else None
    exxsh_np = exxsh.numpy() if exxsh is not None else None
    if exxsh_np is not None and exxsh_np.ndim == 3:
        exxsh_np = exxsh_np[0]  # [1,H,W] -> [H,W]

    # Grid-to-original-pixel scale factors for CSV coordinates
    if disp_np is not None:
        _grid_h, _grid_w = disp_np.shape[1], disp_np.shape[2]
    elif strain_np is not None:
        _grid_h, _grid_w = strain_np.shape[1], strain_np.shape[2]
    else:
        _grid_h, _grid_w = 1, 1
    _coord_sx = W_orig / _grid_w
    _coord_sy = H_orig / _grid_h

    if disp_np is not None and strain_np is not None:
        # Both: combine into one CSV
        d = disp_np
        s = strain_np
        if s.shape[1:] != d.shape[1:]:
            # Interpolate strain to match displacement grid
            s_t = torch.from_numpy(s).unsqueeze(0).float()
            s_t = torch.nn.functional.interpolate(s_t, size=(d.shape[1], d.shape[2]), mode='bilinear', align_corners=False)
            s = s_t[0].numpy()
        rows = []
        stride = max(1, int(output_stride))
        n_strain = s.shape[0]
        for i in range(0, d.shape[1], stride):
            for j in range(0, d.shape[2], stride):
                row = {'x_c': j * _coord_sx, 'y_c': i * _coord_sy, 'u': float(d[0, i, j]), 'v': float(d[1, i, j]),
                       'e1': float(s[0, i, j]), 'e2': float(s[1, i, j]),
                       'gamma': float(s[2, i, j]), 'sigma': float(s[3, i, j])}
                if n_strain >= 5:
                    row['exx'] = float(s[4, i, j])
                if exxsh_np is not None:
                    row['exxsh'] = float(exxsh_np[i, j])
                rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(csv_dir, f'{frame_id}.csv'), index=False)
    elif disp_np is not None:
        d = disp_np
        stride = max(1, int(output_stride))
        rows = []
        for i in range(0, d.shape[1], stride):
            for j in range(0, d.shape[2], stride):
                row = {'x_c': j * _coord_sx, 'y_c': i * _coord_sy, 'u': float(d[0, i, j]), 'v': float(d[1, i, j])}
                if exxsh_np is not None:
                    row['exxsh'] = float(exxsh_np[i, j])
                rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(csv_dir, f'{frame_id}.csv'), index=False)
    elif strain_np is not None:
        s = strain_np
        stride = max(1, int(output_stride))
        n_strain = s.shape[0]
        rows = []
        for i in range(0, s.shape[1], stride):
            for j in range(0, s.shape[2], stride):
                row = {'x_c': j * _coord_sx, 'y_c': i * _coord_sy, 'e1': float(s[0, i, j]), 'e2': float(s[1, i, j]),
                       'gamma': float(s[2, i, j]), 'sigma': float(s[3, i, j])}
                if n_strain >= 5:
                    row['exx'] = float(s[4, i, j])
                rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(csv_dir, f'{frame_id}.csv'), index=False)
    
    print(f"Results saved to {output_dir}/csv/{frame_id}.csv, {output_dir}/npy/{frame_id}.npy")
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run DIC inference')
    parser.add_argument('--ref_img', type=str, required=True,
                       help='Path to reference image')
    parser.add_argument('--def_img', type=str, required=True,
                       help='Path to deformed image')
    parser.add_argument('--displacement_model', type=str, default=None,
                       help='Path to displacement model checkpoint')
    parser.add_argument('--strain_model', type=str, default=None,
                       help='Path to strain model checkpoint')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device (auto/cuda/mps/cpu). auto detects best available')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory')
    parser.add_argument('--displacement_iters', type=int, default=None,
                       help='RAFT iterations (default: from checkpoint, or 12)')
    parser.add_argument('--displacement_hidden_dim', type=int, default=None,
                       help='Shiftia hidden_dim (default: from checkpoint, or 128)')
    parser.add_argument('--roi', type=str, default=None,
                       help='ROI as x1,y1,x2,y2 (e.g. 10,20,200,300) to crop images before inference')
    parser.add_argument('--infer_size', type=int, default=256,
                       help='Resize images to this before inference (smaller = faster). 0 = full res')
    parser.add_argument('--output_stride', type=int, default=1,
                       help='Subsample output grid (1=all points, 2=every 2nd, 4=every 4th)')
    
    args = parser.parse_args()
    
    if not args.displacement_model and not args.strain_model:
        print("Error: At least one model checkpoint must be provided")
        exit(1)
    
    roi_tuple = None
    if args.roi:
        parts = [int(x.strip()) for x in args.roi.split(',')]
        if len(parts) == 4:
            roi_tuple = tuple(parts)
    run_inference(
        args.ref_img,
        args.def_img,
        displacement_checkpoint=args.displacement_model,
        strain_checkpoint=args.strain_model,
        device=args.device,
        output_dir=args.output_dir,
        frame_id=Path(args.def_img).stem if args.def_img else None,
        displacement_iters=args.displacement_iters,
        displacement_hidden_dim=args.displacement_hidden_dim,
        roi=roi_tuple,
        infer_size=args.infer_size,
        output_stride=args.output_stride,
    )
