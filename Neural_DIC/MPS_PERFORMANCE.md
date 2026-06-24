# MPS Performance Guide

## Why MPS Can Be Slower Than CPU

MPS (Metal Performance Shaders) on Apple Silicon can sometimes be slower than CPU for several reasons:

### 1. **Small Batch Sizes**
- **Issue**: MPS has significant overhead for launching GPU kernels
- **Impact**: With `batch_size=1`, the overhead can exceed computation time
- **Solution**: Use larger batch sizes (4-8+) for MPS

### 2. **GRU Operations**
- **Issue**: GRU/RNN operations on MPS are not as optimized as on CUDA
- **Impact**: The iterative GRU in UpdateBlock can be slow
- **Solution**: Reduce iterations or use CPU for GRU-heavy models

### 3. **Memory Transfer Overhead**
- **Issue**: CPU-GPU transfers have overhead on MPS
- **Impact**: Frequent `.to(device)` calls add latency
- **Solution**: Minimize transfers, keep data on GPU

### 4. **Small Operations**
- **Issue**: Many small operations have high kernel launch overhead
- **Impact**: Operations on small tensors are inefficient
- **Solution**: Batch operations together

### 5. **Correlation Volume Computation**
- **Issue**: Large matmul operations may not be fully optimized
- **Impact**: The correlation volume computation can be slow
- **Solution**: Use smaller correlation windows or fewer levels

## Recommendations

### For MPS (Apple Silicon):
1. **Use larger batch sizes**: `--batch_size 4` or higher
2. **Reduce iterations**: `--iters 2` or `--iters 3` (fewer GRU steps)
3. **Use CPU for small batches**: If batch_size=1, CPU is often faster
4. **Warm up**: First iteration is slower due to kernel compilation

### For CPU:
1. **Small batches work fine**: `--batch_size 1` is acceptable
2. **More iterations OK**: CPU handles GRU well
3. **Lower overhead**: No GPU kernel launch overhead

### Performance Comparison (Expected):

| Device | Batch Size | Iterations | Speed |
|--------|-----------|------------|-------|
| CPU    | 1         | 2          | Baseline |
| MPS    | 1         | 2          | **Slower** (overhead) |
| MPS    | 4         | 2          | **Faster** (if memory allows) |
| CPU    | 4         | 2          | Similar to MPS batch=4 |

## Quick Fix: Use CPU for Small Batches

If you're using `batch_size=1`, CPU is often faster:

```bash
# Faster for batch_size=1
python train_displacement.py --device cpu --batch_size 1 --iters 2

# Faster for batch_size=4+
python train_displacement.py --device mps --batch_size 4 --iters 2
```

## Optimizations Applied

The code now includes:
- Automatic device selection (prefers CUDA > MPS > CPU)
- MPS-specific optimizations (no pin_memory, no non_blocking)
- Contiguous tensor handling for MPS compatibility
