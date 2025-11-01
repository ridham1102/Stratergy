# B120G GPU-Accelerated Backtesting Engine

This project contains a highly optimized, GPU-accelerated version of the B120G options trading backtesting script. The original Python script, which relied on Pandas and row-by-row iteration, has been re-engineered to use `cuDF` and `CuPy`, enabling massively parallel processing on NVIDIA GPUs.

This version maintains the exact same trading logic as the original script but delivers a significant performance increase, making it suitable for large-scale backtesting and parameter optimization tasks.

## Key Optimizations

1.  **GPU DataFrame Operations**: All data is loaded and processed directly on the GPU using `cuDF`, which eliminates the major bottleneck of CPU-based data manipulation.
2.  **Vectorized Logic**: The core PNL and stop-loss calculations have been rewritten to use vectorized operations instead of native Python loops. This allows the GPU to process thousands of data points in parallel, resulting in a dramatic speedup.
3.  **Pre-emptive Data Loading**: All required data for a given date range is pre-loaded into GPU memory at the start of the backtest. This minimizes I/O overhead and keeps the GPU saturated with data.
4.  **Optimized Strike Selection**: The strike selection process is fully vectorized, allowing for rapid identification of the correct options contracts at each entry point.

## Requirements

*   An NVIDIA GPU with CUDA support (Compute Capability 6.0+ recommended).
*   Conda for environment management.

## Setup Instructions

### 1. Create a Conda Environment

First, create a new Conda environment with the necessary CUDA toolkit and Python version.

```bash
conda create -n gpu_backtest python=3.9
conda activate gpu_backtest
```

### 2. Install RAPIDS cuDF

Next, install the RAPIDS `cuDF` library. This will also install the correct versions of `CuPy` and other necessary dependencies.

```bash
conda install -c rapidsai -c conda-forge -c nvidia cudf=23.10 python=3.9 cudatoolkit=11.8
```

### 3. Install Pandas

You will also need Pandas for loading the initial parameters file.

```bash
pip install pandas
```

## How to Run

1.  **Update File Paths**: Open the `b120g_gpu.py` file and modify the following variables in the `if __name__ == "__main__":` block to point to your data directories and parameter file:
    *   `fut_dir`
    *   `opt_dir`
    *   `params_csv`
    *   `output_csv`

2.  **Activate Conda Environment**: Make sure you have activated the correct Conda environment:
    ```bash
    conda activate gpu_backtest
    ```

3.  **Run the Script**: Execute the script from your terminal:
    ```bash
    python b120g_gpu.py
    ```

The script will first check for GPU availability, then pre-load the data, and finally run the backtest. The results will be saved to the path specified in `output_csv`.
