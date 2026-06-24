"""
PyTorch Dataset for Neural DIC Training Data
Handles image pairs (reference + deformed) with corresponding CSV ground truth data
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Tuple, Dict, Optional, List
import glob


class DICDataset(Dataset):
    """
    Dataset for Digital Image Correlation training data.
    
    Each sample consists of:
    - Reference image (001.jpg)
    - Deformed image (002.jpg, 003.jpg, etc.)
    - Ground truth CSV data with displacement and strain fields
    """
    
    def __init__(
        self,
        data_root: str,
        series_names: Optional[List[str]] = None,
        transform: Optional[transforms.Compose] = None,
        target_fields: Optional[List[str]] = None,
        normalize_images: bool = True,
        roi: Optional[Tuple[int, int, int, int]] = None
    ):
        """
        Args:
            data_root: Root directory containing training data folders
            series_names: List of series to include (e.g., ['MID C', 'TOP AS']). 
                         If None, includes all series found.
            transform: Optional torchvision transforms to apply
            target_fields: List of CSV fields to extract as targets.
                          Default: ['u', 'v', 'e1', 'e2', 'gamma', 'sigma']
            normalize_images: Whether to normalize images to [0, 1] range
            roi: Optional (x1, y1, x2, y2) to crop images and filter coordinates
        """
        self.data_root = data_root
        self.transform = transform
        self.normalize_images = normalize_images
        self.roi = roi
        
        # Default target fields for supervised learning
        if target_fields is None:
            self.target_fields = ['u', 'v', 'e1', 'e2', 'gamma', 'sigma']
        else:
            self.target_fields = target_fields
        
        # Find all series directories
        if series_names is None:
            series_dirs = [d for d in os.listdir(data_root) 
                          if os.path.isdir(os.path.join(data_root, d))]
        else:
            series_dirs = [d for d in os.listdir(data_root) 
                          if os.path.isdir(os.path.join(data_root, d)) and d in series_names]
        
        # Build list of (reference_img, deformed_img, csv_path) tuples
        self.samples = []
        self._image_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        
        for series_dir in series_dirs:
            series_path = os.path.join(data_root, series_dir)
            
            # Find reference image (001)
            ref_img_path = None
            for ext in self._image_exts:
                p = os.path.join(series_path, f'001{ext}')
                if os.path.exists(p) and not os.path.basename(p).startswith('._'):
                    ref_img_path = p
                    break
            ref_csv_path = os.path.join(series_path, '001.csv')
            
            if not os.path.exists(ref_img_path) or not os.path.exists(ref_csv_path):
                print(f"Warning: Reference files not found in {series_path}")
                continue
            
            # Find all deformed images (002, 003, etc.); skip macOS ._ resource forks
            deformed_imgs = []
            for ext in self._image_exts:
                deformed_imgs.extend(glob.glob(os.path.join(series_path, f'[0-9][0-9][0-9]{ext}')))
            deformed_imgs = sorted(set(deformed_imgs))
            deformed_imgs = [
                f for f in deformed_imgs
                if os.path.basename(f).split('.')[0] != '001'
                and not os.path.basename(f).startswith('._')
            ]
            
            for deformed_img_path in deformed_imgs:
                # Get corresponding CSV
                base_name = os.path.splitext(os.path.basename(deformed_img_path))[0]
                csv_path = os.path.join(series_path, f'{base_name}.csv')
                
                if os.path.exists(csv_path):
                    self.samples.append((ref_img_path, deformed_img_path, csv_path, series_dir))
        
        print(f"Loaded {len(self.samples)} image pairs from {len(series_dirs)} series")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a dictionary with:
        - 'reference_image': Reference image tensor [C, H, W]
        - 'deformed_image': Deformed image tensor [C, H, W]
        - 'displacement': Displacement field [u, v] as tensor [N, 2]
        - 'strain': Strain components [e1, e2, gamma, sigma] as tensor [N, 4]
        - 'coordinates': Grid coordinates [x_c, y_c] as tensor [N, 2]
        - 'targets': Dictionary with individual target fields
        """
        ref_img_path, deformed_img_path, csv_path, series_name = self.samples[idx]
        
        # Load images
        ref_image = Image.open(ref_img_path).convert('RGB')
        deformed_image = Image.open(deformed_img_path).convert('RGB')
        
        # Apply transforms if provided
        if self.transform:
            ref_image = self.transform(ref_image)
            deformed_image = self.transform(deformed_image)
        else:
            # Default: convert to tensor
            to_tensor = transforms.ToTensor()
            ref_image = to_tensor(ref_image)
            deformed_image = to_tensor(deformed_image)
        
        # Normalize to [0, 1] if requested
        # Note: transforms.ToTensor() already normalizes to [0, 1], so this mainly
        # handles cases where custom transforms don't include normalization
        if self.normalize_images:
            # Check if image is still a PIL Image (transform didn't convert to tensor)
            if isinstance(ref_image, Image.Image):
                to_tensor = transforms.ToTensor()
                ref_image = to_tensor(ref_image)
                deformed_image = to_tensor(deformed_image)
            # If tensor with uint8 dtype, normalize to [0, 1]
            elif isinstance(ref_image, torch.Tensor) and ref_image.dtype == torch.uint8:
                ref_image = ref_image.float() / 255.0
                deformed_image = deformed_image.float() / 255.0
            # Otherwise, assume already normalized (e.g., from ToTensor())
        
        # Apply ROI crop if specified
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi
            if isinstance(ref_image, torch.Tensor):
                ref_image = ref_image[:, y1:y2, x1:x2]
                deformed_image = deformed_image[:, y1:y2, x1:x2]
            else:
                ref_image = ref_image.crop((x1, y1, x2, y2))
                deformed_image = deformed_image.crop((x1, y1, x2, y2))
        
        # Load CSV data
        df = pd.read_csv(csv_path)
        
        # Clean column names (remove quotes and whitespace)
        df.columns = df.columns.str.strip().str.replace('"', '').str.strip()
        
        # Extract coordinates
        x_c = torch.tensor(df['x_c'].values, dtype=torch.float32)
        y_c = torch.tensor(df['y_c'].values, dtype=torch.float32)
        coordinates = torch.stack([x_c, y_c], dim=1)  # [N, 2]
        
        # Extract displacement fields
        # Some datasets may omit certain columns; zero-fill missing fields so training can proceed.
        if 'u' in df.columns:
            u = torch.tensor(df['u'].values, dtype=torch.float32)
        else:
            u = torch.zeros(len(df), dtype=torch.float32)
        if 'v' in df.columns:
            v = torch.tensor(df['v'].values, dtype=torch.float32)
        else:
            v = torch.zeros(len(df), dtype=torch.float32)
        displacement = torch.stack([u, v], dim=1)  # [N, 2]
        
        # Extract strain components (e1, e2, gamma, sigma; optional exx)
        if 'e1' in df.columns:
            e1 = torch.tensor(df['e1'].values, dtype=torch.float32)
        else:
            e1 = torch.zeros(len(df), dtype=torch.float32)
        if 'e2' in df.columns:
            e2 = torch.tensor(df['e2'].values, dtype=torch.float32)
        else:
            e2 = torch.zeros(len(df), dtype=torch.float32)
        if 'gamma' in df.columns:
            gamma = torch.tensor(df['gamma'].values, dtype=torch.float32)
        else:
            gamma = torch.zeros(len(df), dtype=torch.float32)
        if 'sigma' in df.columns:
            sigma = torch.tensor(df['sigma'].values, dtype=torch.float32)
        else:
            sigma = torch.zeros(len(df), dtype=torch.float32)
        strain = torch.stack([e1, e2, gamma, sigma], dim=1)  # [N, 4]
        if 'exx' in df.columns:
            exx = torch.tensor(df['exx'].values, dtype=torch.float32)
            strain = torch.cat([strain, exx.unsqueeze(1)], dim=1)  # [N, 5]
        elif 'exx' in self.target_fields:
            strain = torch.cat([strain, torch.zeros(len(df), 1, dtype=torch.float32)], dim=1)  # [N, 5] for Tensia
        
        # Build targets dictionary with all requested fields (zero-fill if column missing)
        n_pts = len(df)
        targets = {}
        for field in self.target_fields:
            if field in df.columns:
                targets[field] = torch.tensor(df[field].values, dtype=torch.float32)
            else:
                targets[field] = torch.zeros(n_pts, dtype=torch.float32)
        
        # Apply ROI: filter coordinates inside ROI and translate to ROI-local
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi
            in_roi = (coordinates[:, 0] >= x1) & (coordinates[:, 0] < x2) & (coordinates[:, 1] >= y1) & (coordinates[:, 1] < y2)
            coordinates = coordinates[in_roi] - torch.tensor([x1, y1], dtype=torch.float32)
            displacement = displacement[in_roi]
            strain = strain[in_roi]
            for k in targets:
                targets[k] = targets[k][in_roi]
        
        return {
            'reference_image': ref_image,
            'deformed_image': deformed_image,
            'displacement': displacement,
            'strain': strain,
            'coordinates': coordinates,
            'targets': targets,
            'series': series_name,
            'frame': os.path.basename(deformed_img_path)
        }


class DICDataModule:
    """
    Helper class to manage train/validation/test splits and data loaders
    """
    
    def __init__(
        self,
        data_root: str,
        train_series: Optional[List[str]] = None,
        val_series: Optional[List[str]] = None,
        test_series: Optional[List[str]] = None,
        batch_size: int = 1,
        num_workers: int = 4,
        transform: Optional[transforms.Compose] = None,
        target_fields: Optional[List[str]] = None
    ):
        """
        Args:
            data_root: Root directory containing training data
            train_series: List of series names for training
            val_series: List of series names for validation
            test_series: List of series names for testing
            batch_size: Batch size for data loaders
            num_workers: Number of worker processes for data loading
            transform: Transforms to apply
            target_fields: Target fields to extract from CSV
        """
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = transform
        self.target_fields = target_fields
        
        # If no splits specified, use all data for training
        if train_series is None and val_series is None and test_series is None:
            all_series = [d for d in os.listdir(data_root) 
                         if os.path.isdir(os.path.join(data_root, d))]
            train_series = all_series
        
        self.train_series = train_series or []
        self.val_series = val_series or []
        self.test_series = test_series or []
        
        # Create datasets
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
        if self.train_series:
            self.train_dataset = DICDataset(
                data_root, 
                series_names=self.train_series,
                transform=transform,
                target_fields=target_fields
            )
        
        if self.val_series:
            self.val_dataset = DICDataset(
                data_root,
                series_names=self.val_series,
                transform=transform,
                target_fields=target_fields
            )
        
        if self.test_series:
            self.test_dataset = DICDataset(
                data_root,
                series_names=self.test_series,
                transform=transform,
                target_fields=target_fields
            )
    
    def train_dataloader(self) -> DataLoader:
        """Returns training data loader"""
        if self.train_dataset is None:
            raise ValueError("No training series specified")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self) -> DataLoader:
        """Returns validation data loader"""
        if self.val_dataset is None:
            raise ValueError("No validation series specified")
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self) -> DataLoader:
        """Returns test data loader"""
        if self.test_dataset is None:
            raise ValueError("No test series specified")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function to handle variable-sized displacement/strain fields.
    Since each CSV may have different numbers of grid points, we pad to the maximum.
    """
    # Find maximum number of grid points
    max_points = max([item['displacement'].shape[0] for item in batch])
    
    batch_size = len(batch)
    img_height, img_width = batch[0]['reference_image'].shape[1:]
    
    # Initialize batched tensors
    reference_images = torch.stack([item['reference_image'] for item in batch])
    deformed_images = torch.stack([item['deformed_image'] for item in batch])
    
    # Pad displacement and strain fields
    displacements = []
    strains = []
    coordinates = []
    masks = []  # Mask to indicate valid points
    
    for item in batch:
        n_points = item['displacement'].shape[0]
        padding = max_points - n_points
        
        # Pad displacement
        disp_padded = torch.nn.functional.pad(
            item['displacement'], 
            (0, 0, 0, padding), 
            mode='constant', 
            value=0
        )
        displacements.append(disp_padded)
        
        # Pad strain
        strain_padded = torch.nn.functional.pad(
            item['strain'],
            (0, 0, 0, padding),
            mode='constant',
            value=0
        )
        strains.append(strain_padded)
        
        # Pad coordinates
        coord_padded = torch.nn.functional.pad(
            item['coordinates'],
            (0, 0, 0, padding),
            mode='constant',
            value=0
        )
        coordinates.append(coord_padded)
        
        # Create mask (1 for valid points, 0 for padding)
        mask = torch.ones(max_points, dtype=torch.bool)
        mask[n_points:] = False
        masks.append(mask)
    
    displacements = torch.stack(displacements)  # [B, max_points, 2]
    strains = torch.stack(strains)  # [B, max_points, 4]
    coordinates = torch.stack(coordinates)  # [B, max_points, 2]
    masks = torch.stack(masks)  # [B, max_points]
    
    # Handle targets dictionary
    targets_dict = {}
    if batch[0]['targets']:
        for key in batch[0]['targets'].keys():
            target_list = []
            for item in batch:
                n_points = item['targets'][key].shape[0]
                padding = max_points - n_points
                target_padded = torch.nn.functional.pad(
                    item['targets'][key],
                    (0, padding),
                    mode='constant',
                    value=0
                )
                target_list.append(target_padded)
            targets_dict[key] = torch.stack(target_list)  # [B, max_points]
    
    return {
        'reference_image': reference_images,
        'deformed_image': deformed_images,
        'displacement': displacements,
        'strain': strains,
        'coordinates': coordinates,
        'mask': masks,
        'targets': targets_dict,
        'series': [item['series'] for item in batch],
        'frame': [item['frame'] for item in batch]
    }
