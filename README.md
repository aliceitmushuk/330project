# Finite-Sample Suboptimality Certificates for Surrogate Optimization

This repository contains code to reproduce the SFU benchmark experiments for finite-sample suboptimality certificates in surrogate optimization.

The experiment converts SFU minimization functions `g(x)` into maximization objectives `f(x) = -g(x)`, trains a neural-network surrogate on uniformly sampled points, optimizes the surrogate by random search, and computes one-sided conformal certificates for the true-objective suboptimality gap.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Project_testing_330.ipynb        # original notebook
├── manuscript/
│   └── manuscript.tex                   # LaTeX draft, if included
├── scripts/
│   └── quick_test.sh                    # small smoke test
├── src/
│   └── surrogate_benchmark.py           # cleaned reproducible script
└── results/
    └── .gitkeep                         # outputs are generated here
```

## Setup

Create a fresh Python environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA, install the PyTorch build matching your CUDA version from the official PyTorch instructions, then install the remaining packages from `requirements.txt`.

## Quick reproducibility check

Run a small smoke test first:

```bash
bash scripts/quick_test.sh
```

This should create:

```text
results/quick_test/surrogate_benchmark_results.csv
results/quick_test/overestimation_diagnostic.csv
results/quick_test/summary.txt
```

## Full experiment

The full experiment uses the same default settings as the uploaded notebook:

```bash
python src/surrogate_benchmark.py --output-dir results/full
```

Default settings:

```text
seed = 123
n_train = 10000
n_proxy_search = 1000000
n_calib = 1000
epochs = 200
batch_size = 512
hidden = 128
depth = 3
learning_rate = 5e-4
```

The script automatically uses GPU if PyTorch detects CUDA.

## Custom runs

For faster debugging, reduce the sample sizes:

```bash
python src/surrogate_benchmark.py \
  --max-problems 3 \
  --n-train 1000 \
  --n-proxy-search 10000 \
  --n-calib 500 \
  --epochs 10 \
  --output-dir results/debug
```

## Main outputs

`surrogate_benchmark_results.csv` contains one row per benchmark function, including:

- true optimum and true optimal value;
- surrogate-selected point and surrogate value;
- true objective value at the surrogate-selected point;
- observed true suboptimality gap;
- conformal residual quantiles at levels 0.95 and 0.90;
- certificate upper bounds;
- indicators for whether the observed gap exceeds each certificate.

`overestimation_diagnostic.csv` records whether the surrogate overestimates the true objective at the selected point.

## Notes on reproducibility

The cleaned script removes the Colab-specific `os.chdir(...)` and `/content/...` output path from the original notebook. Random seeds are set for Python, NumPy, and PyTorch. Exact numerical results can still vary slightly across CPU/GPU hardware, PyTorch versions, and CUDA kernels.
