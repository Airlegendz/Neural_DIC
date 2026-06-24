#!/bin/bash
# Training script wrapper that handles OpenMP issues on macOS

# Set OpenMP environment variable to avoid conflicts
export KMP_DUPLICATE_LIB_OK=TRUE

# Set number of threads for CPU training (optional, can improve performance)
export OMP_NUM_THREADS=4

# Run the training script with all passed arguments
python "$@"
