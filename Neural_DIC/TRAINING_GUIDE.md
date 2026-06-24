# Training Guide for Shiftia and Tensia

This guide explains how to train both models for DIC (Digital Image Correlation).

## Prerequisites

1. **Install dependencies:**
```bash
cd Neural_DIC
pip install -r requirements.txt
```

2. **Verify your data structure:**
```
Neural_DIC_Training_data/
├── MID C/
│   ├── 001.jpg, 001.csv (reference)
│   ├── 002.jpg, 002.csv
│   └── ...
├── TOP AS/
├── TOP C/
└── TOP RS/
```

## Training Shiftia (Displacement Network)

### Basic Training

Train with default settings (uses all available series):

```bash
python train_displacement.py
```

### Custom Training

Train with specific series splits:

```bash
python train_displacement.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda \
    --save_dir checkpoints/displacement
```

### All Parameters

```bash
python train_displacement.py \
    --data_root Neural_DIC_Training_data \      # Path to training data
    --train_series "MID C" "TOP AS" \           # Training series (space-separated)
    --val_series "TOP C" \                      # Validation series
    --batch_size 4 \                            # Batch size (reduce if OOM)
    --epochs 100 \                               # Number of epochs
    --lr 1e-4 \                                  # Learning rate
    --num_workers 4 \                           # Data loading workers
    --device cuda \                              # cuda or cpu
    --save_dir checkpoints/displacement \        # Where to save checkpoints
    --resume checkpoints/displacement/checkpoint_epoch_50.pth  # Resume from checkpoint
```

### Training on CPU

```bash
python train_displacement.py --device cpu --batch_size 2 --num_workers 2
```

## Training Tensia (Strain Network)

### Basic Training

```bash
python train_strain.py
```

### Custom Training

```bash
python train_strain.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda \
    --save_dir checkpoints/strain
```

### All Parameters

```bash
python train_strain.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --num_workers 4 \
    --device cuda \
    --save_dir checkpoints/strain \
    --resume checkpoints/strain/checkpoint_epoch_50.pth
```

## Recommended Training Workflow

### Step 1: Train Shiftia First

Since displacement is often needed for strain computation, train Shiftia first:

```bash
# Train displacement network
python train_displacement.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda \
    --save_dir checkpoints/displacement
```

**Expected output:**
- Checkpoints saved every 10 epochs in `checkpoints/displacement/`
- Best model saved as `checkpoints/displacement/best_model.pth`
- Training logs showing loss per epoch

### Step 2: Train Tensia Independently

Tensia can be trained independently (doesn't need Shiftia):

```bash
# Train strain network
python train_strain.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda \
    --save_dir checkpoints/strain
```

**Expected output:**
- Checkpoints saved every 10 epochs in `checkpoints/strain/`
- Best model saved as `checkpoints/strain/best_model.pth`
- Training logs showing loss per epoch

## Training Tips

### 1. **Memory Issues (Out of Memory)**

If you get CUDA out of memory errors:

```bash
# Reduce batch size
python train_displacement.py --batch_size 2

# Or reduce number of workers
python train_displacement.py --batch_size 4 --num_workers 2
```

### 2. **Slow Training**

- Reduce `num_workers` if data loading is slow
- Use smaller batch size if memory is limited
- Consider reducing image resolution in dataset (modify dataset.py)

### 3. **Learning Rate Tuning**

If loss doesn't decrease:
- Try lower learning rate: `--lr 5e-5` or `--lr 1e-5`
- If loss decreases too slowly: `--lr 2e-4` or `--lr 5e-4`

### 4. **Resume Training**

To continue from a checkpoint:

```bash
python train_displacement.py \
    --resume checkpoints/displacement/checkpoint_epoch_50.pth \
    --epochs 100
```

### 5. **Monitor Training**

Watch the console output for:
- Training loss per batch
- Validation loss per epoch
- Best model saves

## Example Training Session

### Quick Start (5 epochs for testing)

```bash
# Test Shiftia
python train_displacement.py \
    --train_series "MID C" \
    --val_series "TOP C" \
    --epochs 5 \
    --batch_size 2

# Test Tensia
python train_strain.py \
    --train_series "MID C" \
    --val_series "TOP C" \
    --epochs 5 \
    --batch_size 2
```

### Full Training (Recommended)

```bash
# Train Shiftia - Full training
python train_displacement.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda \
    --save_dir checkpoints/displacement

# Train Tensia - Full training
python train_strain.py \
    --data_root Neural_DIC_Training_data \
    --train_series "MID C" "TOP AS" \
    --val_series "TOP C" \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --device cuda \
    --save_dir checkpoints/strain
```

## What Gets Saved

### Checkpoints Structure

```
checkpoints/
├── displacement/
│   ├── best_model.pth              # Best model (lowest validation loss)
│   ├── checkpoint_epoch_10.pth     # Checkpoint every 10 epochs
│   ├── checkpoint_epoch_20.pth
│   └── ...
└── strain/
    ├── best_model.pth
    ├── checkpoint_epoch_10.pth
    └── ...
```

### Checkpoint Contents

Each checkpoint contains:
- `model_state_dict`: Model weights
- `optimizer_state_dict`: Optimizer state (for resuming)
- `epoch`: Current epoch number
- `val_loss` or `train_loss`: Loss value

## Using Trained Models

After training, use the models for inference:

```bash
python inference.py \
    --ref_img path/to/reference.jpg \
    --def_img path/to/deformed.jpg \
    --displacement_model checkpoints/displacement/best_model.pth \
    --strain_model checkpoints/strain/best_model.pth \
    --output_dir outputs
```

## Troubleshooting

### Issue: "No module named 'models'"

**Solution:** Make sure you're in the `Neural_DIC` directory:
```bash
cd Neural_DIC
python train_displacement.py
```

### Issue: "CUDA out of memory"

**Solution:** Reduce batch size or use CPU:
```bash
python train_displacement.py --batch_size 2 --device cpu
```

### Issue: "FileNotFoundError: Neural_DIC_Training_data"

**Solution:** Check the data path:
```bash
# Use absolute path or relative path from Neural_DIC directory
python train_displacement.py --data_root Neural_DIC_Training_data
```

### Issue: Training loss is NaN

**Solution:** 
- Reduce learning rate: `--lr 1e-5`
- Check data for invalid values
- Ensure images are properly loaded

## Next Steps

After training:
1. Evaluate on test data
2. Use `inference.py` to predict on new images
3. Visualize results using `utils.py` functions
4. Fine-tune hyperparameters if needed
