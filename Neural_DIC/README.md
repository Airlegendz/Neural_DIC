# Neural_DIC

Deep Learning-based Digital Image Correlation (DIC) training framework.

**Standalone Implementation**: This codebase is completely self-contained and does not depend on any external DIC implementations. All models, datasets, and utilities are implemented from scratch.

## Dataset Structure

The training data is organized as follows:
```
Neural_DIC_Training_data/
├── MID C/
│   ├── 001.jpg (reference image)
│   ├── 001.csv (reference CSV - all zeros)
│   ├── 002.jpg (deformed frame 1)
│   ├── 002.csv (ground truth for frame 1)
│   └── ...
├── TOP AS/
│   └── ...
├── TOP C/
│   └── ...
└── TOP RS/
    └── ...
```

### CSV File Format

Each CSV file contains ground-truth DIC data exported from VIC-2D:

- **x_c, y_c**: Reference (undeformed) pixel coordinates of each grid point
- **u, v**: Ground-truth displacement fields (u = x - x_c, v = y - y_c)
- **u_c, v_c**: Displacement values (scaled to physical units)
- **e1, e2**: Normal strain components (εxx and εyy)
- **gamma**: Engineering shear strain γxy
- **sigma**: Von Mises equivalent strain
- **x, y**: Deformed pixel coordinates
- **exx, eyy, exy**: Additional strain components

## Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Dataset Usage

```python
from dataset import DICDataset
from torch.utils.data import DataLoader
from torchvision import transforms

# Create dataset
dataset = DICDataset(
    data_root='Neural_DIC_Training_data',
    series_names=['MID C'],  # or None for all series
    transform=transforms.ToTensor(),
    target_fields=['u', 'v', 'e1', 'e2', 'gamma', 'sigma']
)

# Create data loader
dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn  # Handles variable-sized grids
)

# Iterate through data
for batch in dataloader:
    ref_img = batch['reference_image']      # [B, C, H, W]
    def_img = batch['deformed_image']       # [B, C, H, W]
    displacement = batch['displacement']   # [B, N, 2] (u, v)
    strain = batch['strain']                # [B, N, 4] (e1, e2, gamma, sigma)
    coordinates = batch['coordinates']      # [B, N, 2] (x_c, y_c)
    mask = batch['mask']                    # [B, N] (valid points)
```

### Using DataModule for Train/Val/Test Splits

```python
from dataset import DICDataModule

data_module = DICDataModule(
    data_root='Neural_DIC_Training_data',
    train_series=['MID C', 'TOP AS'],
    val_series=['TOP C'],
    test_series=['TOP RS'],
    batch_size=4,
    num_workers=2
)

train_loader = data_module.train_dataloader()
val_loader = data_module.val_dataloader()
test_loader = data_module.test_dataloader()
```

### Example Training Loop

See `example_usage.py` for a complete example of how to use the dataset in a training loop.

## Dataset Features

- **Automatic pairing**: Pairs reference images (001) with deformed frames (002+)
- **Flexible target selection**: Choose which CSV fields to extract as targets
- **Variable grid handling**: Custom collate function handles different grid sizes
- **Multiple series support**: Load from one or all data series
- **Train/Val/Test splits**: Easy data splitting by series

## Data Format

Each sample returns a dictionary with:

- `reference_image`: Reference (undeformed) image tensor [C, H, W]
- `deformed_image`: Deformed image tensor [C, H, W]
- `displacement`: Displacement field [N, 2] containing (u, v)
- `strain`: Strain components [N, 4] containing (e1, e2, gamma, sigma)
- `coordinates`: Grid coordinates [N, 2] containing (x_c, y_c)
- `targets`: Dictionary with individual target fields
- `series`: Series name (e.g., 'MID C')
- `frame`: Frame filename (e.g., '002.jpg')

## Models

### Shiftia (RAFT-inspired Displacement Network)

A RAFT-inspired dense optical flow network that predicts full-field displacement (u, v) from image pairs.

**Architecture:**
- Feature encoder for image pairs
- Context encoder for reference image
- Correlation volume computation
- Iterative refinement with update blocks
- Dense displacement field output

**Training:**
```bash
python train_displacement.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda
```

### Tensia (Strain Network)

An independent strain network that predicts strain directly from images using ground truth shear strain (gamma) and shape information.

**Architecture:**
- Encoder-decoder with skip connections
- Shape-aware branch for geometry processing
- Direct strain prediction (e1, e2, gamma, sigma)
- Independent of displacement predictions

**Training:**
```bash
python train_strain.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda
```

### Combined Model

Both networks can be used together via `DICModel`:

```python
from models import DICModel, Shiftia, Tensia

# Create combined model
model = DICModel(
    displacement_net=Shiftia(num_iterations=12),
    strain_net=Tensia(input_dim=2, output_dim=4),
    train_displacement=True,
    train_strain=True
)

# Forward pass
results = model(image_pair, return_displacement=True, return_strain=True)
displacement = results['displacement']  # [B, 2, H, W]
strain = results['strain']  # [B, 4, H, W]
```

## Inference

Run inference on image pairs:

```bash
python inference.py \
    --ref_img path/to/reference.jpg \
    --def_img path/to/deformed.jpg \
    --displacement_model checkpoints/displacement/best_model.pth \
    --strain_model checkpoints/strain/best_model.pth \
    --output_dir outputs
```

Or use programmatically:

```python
from utils import predict_on_image_pair
from models import Shiftia, Tensia

displacement_model = load_model(Shiftia, 'checkpoints/displacement/best_model.pth')
strain_model = load_model(Tensia, 'checkpoints/strain/best_model.pth')

results = predict_on_image_pair(
    displacement_model,
    strain_model,
    'ref.jpg',
    'def.jpg',
    visualize=True
)
```

## Visualization

Visualize displacement and strain fields:

```python
from utils import visualize_displacement, visualize_strain

# Visualize displacement field
visualize_displacement(displacement, save_path='displacement.png')

# Visualize strain field
visualize_strain(strain, save_path='strain.png', component='all')
```

## Model Architecture Details

### Shiftia
- **Input**: Image pair [B, 2, H, W] (concatenated reference and deformed images)
- **Output**: Dense displacement field [B, 2, H, W] (u, v)
- **Key Features**:
  - Multi-scale feature extraction
  - Correlation volume computation
  - Iterative refinement (12 iterations by default)
  - Context-aware updates

### Tensia
- **Input**: Image pair [B, 2, H, W]
- **Output**: Dense strain field [B, 4, H, W] (e1, e2, gamma, sigma)
- **Key Features**:
  - Encoder-decoder with skip connections
  - Shape-aware processing branch
  - Direct strain prediction (independent of displacement)
  - Weighted loss emphasizing shear strain (gamma)

## Notes

- The reference image (001) has zero displacement and strain values
- Each CSV may have different numbers of grid points
- The collate function pads to the maximum grid size in each batch
- Use the `mask` tensor to identify valid (non-padded) points
- Models can be trained independently or jointly
- Shiftia uses iterative refinement for accurate flow estimation
- Tensia directly predicts strain without relying on displacement gradients