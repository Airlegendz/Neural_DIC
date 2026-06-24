# Batch Size Recommendations

## Quick Recommendations

### For CPU:
- **Recommended**: `batch_size=2` to `batch_size=4`
- **Maximum**: `batch_size=8` (if you have enough RAM)
- **Minimum**: `batch_size=1` works fine

### For MPS (Apple Silicon GPU):
- **Recommended**: `batch_size=4` to `batch_size=8`
- **Minimum**: `batch_size=4` (smaller batches have high overhead)
- **Maximum**: Depends on GPU memory (usually 8-16)

## Why These Numbers?

### CPU Performance:
- **batch_size=1**: Works but slower (more iterations)
- **batch_size=2-4**: Good balance of speed and memory
- **batch_size=8+**: Faster but uses more RAM

### MPS Performance:
- **batch_size=1-2**: **SLOW** (overhead > computation time)
- **batch_size=4**: Good starting point
- **batch_size=8**: Optimal for most cases
- **batch_size=16+**: May cause out-of-memory errors

## Memory Considerations

Your images are **1080x1920 pixels**, which is large. Here's memory usage:

| Batch Size | Approx. Memory (CPU) | Approx. Memory (MPS) |
|------------|----------------------|---------------------|
| 1          | ~500 MB              | ~1 GB               |
| 2          | ~1 GB                | ~2 GB               |
| 4          | ~2 GB                | ~4 GB               |
| 8          | ~4 GB                | ~8 GB               |

## Recommended Commands

### Start with CPU, batch_size=2:
```bash
python train_displacement.py \
  --device cpu \
  --batch_size 2 \
  --iters 2 \
  --epochs 3
```

### If that works, try batch_size=4:
```bash
python train_displacement.py \
  --device cpu \
  --batch_size 4 \
  --iters 2 \
  --epochs 3
```

### For MPS (if you have enough GPU memory):
```bash
python train_displacement.py \
  --device mps \
  --batch_size 4 \
  --iters 2 \
  --epochs 3
```

### If MPS batch_size=4 works, try 8:
```bash
python train_displacement.py \
  --device mps \
  --batch_size 8 \
  --iters 2 \
  --epochs 3
```

## How to Find Your Optimal Batch Size

1. **Start small**: `batch_size=2` on CPU
2. **Increase gradually**: Try 4, then 8
3. **Watch for errors**: 
   - "Out of memory" = too large, reduce
   - Very slow = too small, increase
4. **For MPS**: Start at 4, don't go below 4

## Performance Expectations

| Device | Batch Size | Speed (relative) |
|--------|-----------|-----------------|
| CPU    | 1         | 1x (baseline)   |
| CPU    | 2         | 1.5x            |
| CPU    | 4         | 2x              |
| CPU    | 8         | 2.5x            |
| MPS    | 1         | 0.5x (SLOW!)    |
| MPS    | 2         | 0.7x (SLOW!)    |
| MPS    | 4         | 2x              |
| MPS    | 8         | 3-4x            |

## My Recommendation for You

Based on your setup (241 image pairs, large images):

**Start with:**
```bash
python train_displacement.py \
  --device cpu \
  --batch_size 2 \
  --iters 2 \
  --num_workers 0
```

**If that works well, try:**
```bash
python train_displacement.py \
  --device cpu \
  --batch_size 4 \
  --iters 2 \
  --num_workers 0
```

**For MPS (only if batch_size >= 4):**
```bash
python train_displacement.py \
  --device mps \
  --batch_size 4 \
  --iters 2 \
  --num_workers 0
```

## Troubleshooting

**Out of Memory Error:**
- Reduce batch_size by half
- Reduce `--iters` (fewer RAFT iterations)
- Use CPU instead of MPS

**Too Slow:**
- Increase batch_size (if memory allows)
- Reduce `--iters` to 1 or 2
- Use MPS with batch_size >= 4
