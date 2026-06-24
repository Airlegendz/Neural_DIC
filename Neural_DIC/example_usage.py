"""
Example script showing how to use the DICDataset for training
"""

import torch
from torchvision import transforms
from dataset import DICDataset, DICDataModule, collate_fn
from torch.utils.data import DataLoader

# Configuration
DATA_ROOT = 'Neural_DIC_Training_data'
BATCH_SIZE = 4
NUM_WORKERS = 2

# Define image transforms (optional)
# You can add data augmentation here
transform = transforms.Compose([
    transforms.ToTensor(),
    # Add more transforms as needed:
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Option 1: Create dataset directly
print("=" * 50)
print("Option 1: Direct Dataset Usage")
print("=" * 50)

dataset = DICDataset(
    data_root=DATA_ROOT,
    series_names=['MID C'],  # Use specific series, or None for all
    transform=transform,
    target_fields=['u', 'v', 'e1', 'e2', 'gamma', 'sigma']
)

print(f"Dataset size: {len(dataset)}")

# Get a single sample
sample = dataset[0]
print(f"\nSample keys: {sample.keys()}")
print(f"Reference image shape: {sample['reference_image'].shape}")
print(f"Deformed image shape: {sample['deformed_image'].shape}")
print(f"Displacement shape: {sample['displacement'].shape}")
print(f"Strain shape: {sample['strain'].shape}")
print(f"Coordinates shape: {sample['coordinates'].shape}")
print(f"Series: {sample['series']}")
print(f"Frame: {sample['frame']}")

# Create data loader with custom collate function
dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn,
    pin_memory=True if torch.cuda.is_available() else False
)

# Iterate through batches
print("\n" + "=" * 50)
print("Iterating through batches:")
print("=" * 50)

for i, batch in enumerate(dataloader):
    print(f"\nBatch {i+1}:")
    print(f"  Reference images: {batch['reference_image'].shape}")
    print(f"  Deformed images: {batch['deformed_image'].shape}")
    print(f"  Displacements: {batch['displacement'].shape}")
    print(f"  Strains: {batch['strain'].shape}")
    print(f"  Coordinates: {batch['coordinates'].shape}")
    print(f"  Mask shape: {batch['mask'].shape}")
    print(f"  Valid points per sample: {batch['mask'].sum(dim=1).tolist()}")
    
    if i >= 2:  # Just show first 3 batches
        break

# Option 2: Use DataModule for train/val/test splits
print("\n" + "=" * 50)
print("Option 2: Using DataModule for Train/Val/Test Splits")
print("=" * 50)

data_module = DICDataModule(
    data_root=DATA_ROOT,
    train_series=['MID C', 'TOP AS'],  # Training series
    val_series=['TOP C'],  # Validation series
    test_series=['TOP RS'],  # Test series
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    transform=transform,
    target_fields=['u', 'v', 'e1', 'e2', 'gamma', 'sigma']
)

# Get data loaders
train_loader = data_module.train_dataloader()
val_loader = data_module.val_dataloader()
test_loader = data_module.test_dataloader()

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# Example training loop structure
print("\n" + "=" * 50)
print("Example Training Loop Structure:")
print("=" * 50)

def example_training_loop(model, train_loader, device):
    """Example of how to use the data in a training loop"""
    model.train()
    
    for batch_idx, batch in enumerate(train_loader):
        # Move to device
        ref_img = batch['reference_image'].to(device)
        def_img = batch['deformed_image'].to(device)
        displacement_gt = batch['displacement'].to(device)
        strain_gt = batch['strain'].to(device)
        mask = batch['mask'].to(device)
        
        # Forward pass
        # pred_displacement, pred_strain = model(ref_img, def_img)
        
        # Compute loss (only on valid points)
        # loss = compute_loss(pred_displacement, displacement_gt, mask)
        
        # Backward pass
        # loss.backward()
        # optimizer.step()
        
        if batch_idx == 0:
            print(f"  Batch shape check:")
            print(f"    Reference images on {device}: {ref_img.shape}")
            print(f"    Deformed images on {device}: {def_img.shape}")
            print(f"    Ground truth displacements: {displacement_gt.shape}")
            print(f"    Ground truth strains: {strain_gt.shape}")
            print(f"    Mask: {mask.shape}")
            break

# Uncomment to test with a dummy model
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# example_training_loop(None, train_loader, device)

print("\n" + "=" * 50)
print("Dataset setup complete!")
print("=" * 50)
