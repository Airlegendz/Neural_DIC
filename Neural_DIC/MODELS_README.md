# RAFT/CNN DIC Models Documentation

## Overview

**Note**: This is a standalone implementation. It does not depend on or import from the Deep-Dic reference folder. All code is self-contained within the `Neural_DIC` directory.

This implementation provides two deep learning models for Digital Image Correlation (DIC):

1. **Shiftia**: RAFT-inspired dense optical flow network for full-field displacement prediction
2. **Tensia**: Independent CNN network for direct strain prediction using shear strain and shape information

Both models are designed to work with the DIC dataset format and can be trained independently or used together.

## File Structure

```
Neural_DIC/
├── models.py              # Model architectures (Shiftia, Tensia, DICModel)
├── train_displacement.py  # Training script for Shiftia
├── train_strain.py        # Training script for Tensia
├── inference.py           # Inference script for both models
├── utils.py               # Utility functions (visualization, helpers)
├── dataset.py             # PyTorch dataset for DIC data
├── example_usage.py       # Example usage of dataset
└── requirements.txt       # Dependencies
```

## Model Architectures

### Shiftia

**Purpose**: Predicts dense displacement field (u, v) from image pairs

**Key Components**:
- `FeatureEncoder`: Extracts multi-scale features from image pairs
- `ContextEncoder`: Extracts context features from reference image
- `CorrelationVolume`: Builds correlation pyramid for matching
- `UpdateBlock`: Iterative refinement using GRU
- `Shiftia`: Main model combining all components

**Architecture Flow**:
```
Image Pair [B, 2, H, W]
    ↓
FeatureEncoder → Multi-scale features [f1, f2, f3, f4, f5]
    ↓
CorrelationVolume → Correlation pyramid
    ↓
ContextEncoder → Context features
    ↓
UpdateBlock (iterative) → Refined flow
    ↓
Displacement Field [B, 2, H, W]
```

**Training**:
- Input: Image pairs (reference + deformed)
- Target: Dense displacement field (u, v)
- Loss: MSE on final flow + intermediate predictions
- Iterations: 12 refinement steps (default)

### Tensia

**Purpose**: Predicts strain field (e1, e2, gamma, sigma) directly from images

**Key Components**:
- `FeatureEncoder`: Encodes image pair features
- `ShapeBranch`: Processes shape/geometry information
- `Decoder`: Upsamples with skip connections
- `Fusion`: Combines shape and feature information
- `StrainHead`: Final strain prediction

**Architecture Flow**:
```
Image Pair [B, 2, H, W]
    ↓
FeatureEncoder → Encoded features [f1, f2, f3, f4, f5]
    ↓                    ↓
ShapeBranch → Shape features
    ↓                    ↓
Decoder (with skip connections)
    ↓                    ↓
Fusion → Combined features
    ↓
Strain Head
    ↓
Strain Field [B, 4, H, W] (e1, e2, gamma, sigma)
```

**Training**:
- Input: Image pairs (reference + deformed)
- Target: Dense strain field (e1, e2, gamma, sigma)
- Loss: Weighted MSE (higher weight on gamma/shear strain)
- Independent: Does not rely on displacement predictions

## Usage Examples

### Training Shiftia

```python
from train_displacement import train_shiftia

train_shiftia(
    data_root='Neural_DIC_Training_data',
    train_series=['MID C', 'TOP AS'],
    val_series=['TOP C'],
    batch_size=4,
    num_epochs=100,
    learning_rate=1e-4,
    device='cuda',
    save_dir='checkpoints/displacement'
)
```

### Training Tensia

```python
from train_strain import train_tensia

train_tensia(
    data_root='Neural_DIC_Training_data',
    train_series=['MID C', 'TOP AS'],
    val_series=['TOP C'],
    batch_size=4,
    num_epochs=100,
    learning_rate=1e-4,
    device='cuda',
    save_dir='checkpoints/strain'
)
```

### Inference

```python
from models import Shiftia, Tensia
from inference import run_inference

results = run_inference(
    ref_img_path='reference.jpg',
    def_img_path='deformed.jpg',
    displacement_checkpoint='checkpoints/displacement/best_model.pth',
    strain_checkpoint='checkpoints/strain/best_model.pth',
    device='cuda',
    output_dir='outputs',
    visualize=True
)
```

### Using Models Programmatically

```python
import torch
from models import Shiftia, Tensia
from torchvision import transforms
from PIL import Image

# Load models
displacement_model = Shiftia(num_iterations=12)
strain_model = Tensia(input_dim=2, output_dim=4)

# Load checkpoints
displacement_model.load_state_dict(torch.load('checkpoints/displacement/best_model.pth'))
strain_model.load_state_dict(torch.load('checkpoints/strain/best_model.pth'))

# Prepare input
ref_img = Image.open('reference.jpg').convert('RGB')
def_img = Image.open('deformed.jpg').convert('RGB')
transform = transforms.ToTensor()

ref_tensor = transform(ref_img).unsqueeze(0)
def_tensor = transform(def_img).unsqueeze(0)
image_pair = torch.cat([
    ref_tensor.mean(dim=1, keepdim=True),
    def_tensor.mean(dim=1, keepdim=True)
], dim=1)

# Predict
displacement_model.eval()
strain_model.eval()

with torch.no_grad():
    _, displacement = displacement_model(image_pair)
    strain = strain_model(image_pair)

print(f"Displacement shape: {displacement.shape}")
print(f"Strain shape: {strain.shape}")
```

## Key Features

### Shiftia
- ✅ RAFT-inspired architecture for accurate optical flow
- ✅ Iterative refinement for sub-pixel accuracy
- ✅ Multi-scale feature extraction
- ✅ Correlation volume for robust matching
- ✅ Context-aware updates

### Tensia
- ✅ Direct strain prediction (no displacement dependency)
- ✅ Shape-aware processing branch
- ✅ Encoder-decoder with skip connections
- ✅ Weighted loss emphasizing shear strain
- ✅ Independent training capability

## Differences from Deep-DIC

1. **Shiftia**: Uses RAFT-inspired architecture instead of ResNet-based encoder-decoder
   - Iterative refinement with correlation volume
   - More robust to large deformations
   - Better handling of textureless regions

2. **Tensia**: Enhanced with shape-aware branch
   - Explicit shape/geometry processing
   - Better utilization of ground truth shear strain
   - More direct strain prediction

3. **Training**: Separate training scripts with better data handling
   - Sparse-to-dense conversion utilities
   - Better visualization tools
   - More flexible configuration

## Performance Tips

1. **Batch Size**: Start with batch_size=4, increase if memory allows
2. **Learning Rate**: Default 1e-4 works well, adjust based on convergence
3. **Iterations**: Shiftia uses 12 iterations by default (can be reduced for speed)
4. **Device**: CUDA recommended for training, CPU works for inference
5. **Data**: Ensure images are properly normalized and preprocessed

## Troubleshooting

**Out of Memory**:
- Reduce batch size
- Reduce number of iterations in Shiftia
- Use gradient accumulation

**Poor Convergence**:
- Check learning rate (try 1e-5 or 5e-5)
- Verify data loading (check visualization)
- Ensure proper normalization

**Slow Training**:
- Reduce num_workers if data loading is bottleneck
- Use mixed precision training (FP16)
- Reduce image resolution if possible

## Citation

If you use this code, please cite the original Deep-DIC paper and RAFT paper:

```bibtex
@article{yang2022deep,
  title={Deep DIC: Deep learning-based digital image correlation for end-to-end displacement and strain measurement},
  author={Yang, Ru and Li, Yang and Zeng, Danielle and Guo, Ping},
  journal={Journal of Materials Processing Technology},
  volume={302},
  pages={117474},
  year={2022},
  publisher={Elsevier}
}

@inproceedings{teed2020raft,
  title={RAFT: Recurrent All-Pairs Field Transforms for Optical Flow},
  author={Teed, Zachary and Deng, Jia},
  booktitle={ECCV},
  year={2020}
}
```
