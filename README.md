# Finite-Sample Suboptimality Certificates for Surrogate Optimization

This repository contains the manuscript and reproducibility code for the project
**Finite-Sample Suboptimality Certificates for Surrogate Optimization** by Alice Feng and Yinbin Han.

The paper studies the following question:

> If we optimize a cheap surrogate objective instead of an expensive true objective, can we give a finite-sample certificate for how suboptimal the returned solution is under the true objective?

The code in this repository reproduces the synthetic benchmark experiments in the paper using smooth test functions from the SFU optimization benchmark collection.

---

## Paper summary

Many optimization problems in operations research and machine learning involve an expensive true objective, such as a physical experiment, numerical simulation, market A/B test, or costly model evaluation. A common practical approach is to train or use a cheaper surrogate objective and optimize that surrogate instead. However, the point that is optimal for the surrogate can be suboptimal for the true objective.

The paper gives a simple finite-sample certificate for this true-objective suboptimality gap. Let

- `f(x)` be the true objective;
- `fhat(x)` be the surrogate objective;
- `x_star` be a true maximizer of `f`;
- `x_pred` be the point returned by optimizing `fhat`;
- `delta` be the surrogate optimization error, so that
  `sup_x fhat(x) - fhat(x_pred) <= delta`.

The true suboptimality gap is

```text
Delta(x_pred) = f(x_star) - f(x_pred).
```

The key algebraic decomposition is

```text
Delta(x_pred) <= R_star - R_pred + delta,
```

where

```text
R_star = f(x_star) - fhat(x_star),
R_pred = f(x_pred) - fhat(x_pred).
```

The residual `R_pred` is observable after evaluating the true objective once at the returned point `x_pred`. The residual `R_star` is unobserved because the true optimizer `x_star` is unknown. The method uses conformal calibration to upper bound `R_star` by a quantile `q_alpha`. This gives the certificate

```text
Delta(x_pred) <= q_alpha - R_pred + delta
```

with probability at least `1 - alpha`, under an exchangeability assumption on the optimizer residuals.

---

## Main guarantee

The main theorem can be summarized as follows.

Assume the residual at the unknown true optimizer is exchangeable with the calibration residuals:

```text
(R_star, R_1, ..., R_n) are exchangeable.
```

Let `q_alpha` be the conformal one-sided quantile of the calibration residuals. Then

```text
P(Delta(x_pred) <= q_alpha - R_pred + delta) >= 1 - alpha.
```

This is a finite-sample and distribution-free statement. It does not require smoothness, convexity, or asymptotics. The important caveat is that the exchangeability assumption is strong. In the paper, the clean setting where this assumption is justified is a repeated-instance setting, where each historical instance contributes the residual at its own true optimizer.

---

## What the experiments test

The experiments are a diagnostic benchmark rather than the ideal repeated-instance setting.

The SFU benchmark functions are minimization functions `g(x)`. The code converts them into maximization objectives by setting

```text
f(x) = -g(x).
```

For each benchmark function, the experiment:

1. uniformly samples training points from the function domain;
2. evaluates the true objective `f` on those points;
3. trains a neural-network surrogate `fhat`;
4. optimizes the surrogate by large-scale random search;
5. evaluates the true objective once at the surrogate-selected point;
6. computes one-sided conformal residual quantiles from a separate calibration sample;
7. reports whether the observed true suboptimality gap is covered by the certificate.

The paper reports 20 relatively smooth SFU benchmark functions. Highly oscillatory functions are excluded because the residual behavior near the optimizer can differ strongly from the residual behavior at uniformly sampled calibration points.

---

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Project_testing_330.ipynb        # original notebook
├── manuscript/
│   └── manuscript.tex                   # LaTeX manuscript draft
├── scripts/
│   └── quick_test.sh                    # small smoke test
├── src/
│   └── surrogate_benchmark.py           # cleaned reproducible script
└── results/
    └── .gitkeep                         # generated outputs go here
```

---

## Installation

Create a fresh Python environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA, install the PyTorch build matching your CUDA version from the official PyTorch instructions, then install the remaining packages from `requirements.txt`.

---

## Quick reproducibility check

Run a small smoke test first:

```bash
bash scripts/quick_test.sh
```

This runs only a few benchmark problems with reduced training and search sizes. It should create:

```text
results/quick_test/surrogate_benchmark_results.csv
results/quick_test/overestimation_diagnostic.csv
results/quick_test/summary.txt
```

---

## Full experiment

Run the full benchmark with:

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

The full run can take a long time on CPU because it trains a neural network and performs a random search over `1,000,000` candidate points for each benchmark function.

---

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

Available command-line options:

```text
--output-dir        Directory for generated CSV files
--seed              Random seed
--n-train           Number of surrogate training samples per function
--n-proxy-search    Number of random candidates used to optimize the surrogate
--n-calib           Number of calibration samples
--epochs            Number of neural-network training epochs
--batch-size        Training batch size
--lr                Learning rate
--hidden            Hidden-layer width
--depth             Number of hidden layers
--search-chunk      Chunk size for surrogate random search
--max-problems      Optional limit on number of benchmark functions
```

---

## Main outputs

The main output file is:

```text
surrogate_benchmark_results.csv
```

Important columns include:

| Column | Meaning |
| --- | --- |
| `test_function_name` | Name of the SFU benchmark function |
| `dim` | Dimension of the problem |
| `true_optimal_x` | Known optimizer of the true objective |
| `true_optimal_value_f_max` | Known maximum value of `f` |
| `proxy_optimal_x` | Point selected by optimizing the surrogate |
| `proxy_optimal_obj_fhat` | Surrogate value at the selected point |
| `true_obj_at_proxy_x_f` | True objective value at the selected point |
| `actual_suboptimality_gap` | Observed gap `f(x_star) - f(x_pred)` |
| `R_pred_f_minus_fhat_at_proxy` | Observed residual `f(x_pred) - fhat(x_pred)` |
| `proxy_error_residual_q95_alpha_0.05` | One-sided residual quantile for `alpha = 0.05` |
| `proxy_error_residual_q90_alpha_0.10` | One-sided residual quantile for `alpha = 0.10` |
| `certificate_upper_bound_95` | Certificate `q_0.05 - R_pred + delta` |
| `certificate_upper_bound_90` | Certificate `q_0.10 - R_pred + delta` |
| `gap_beyond_95_certificate` | Whether the observed gap exceeds the 95% certificate |
| `gap_beyond_90_certificate` | Whether the observed gap exceeds the 90% certificate |

The script also writes:

```text
overestimation_diagnostic.csv
summary.txt
```

The diagnostic file records whether the surrogate overestimates the true objective at the selected point. The summary file records the device, overestimation frequency, and certificate failure counts.

---

## Connection to manuscript tables

The manuscript contains two main result tables.

**Table 1: Optimization outcomes** corresponds to columns such as:

```text
test_function_name
dim
true_optimal_value_f_max
proxy_optimal_obj_fhat
true_obj_at_proxy_x_f
actual_suboptimality_gap
```

**Table 2: Conformal certificates** corresponds to columns such as:

```text
R_pred_f_minus_fhat_at_proxy
proxy_error_residual_q95_alpha_0.05
proxy_error_residual_q90_alpha_0.10
certificate_upper_bound_95
certificate_upper_bound_90
gap_beyond_95_certificate
gap_beyond_90_certificate
```

Because neural-network training and GPU kernels can be slightly nondeterministic, exact numerical values may vary across hardware, PyTorch versions, and CUDA versions. The qualitative behavior and output structure should remain the same.

---

## Important limitation

The SFU experiments should be interpreted as a stress test of the certificate, not as a setting where the exchangeability assumption is automatically valid. Uniformly sampled calibration points are not necessarily exchangeable with the unknown true optimizer. The repeated-instance setting described in the paper is the more faithful setting for the theorem, because each calibration residual is evaluated at the true optimizer of its own historical instance.

---

## Notes on reproducibility

The cleaned script removes Colab-specific paths such as `os.chdir(...)` and `/content/...` from the original notebook. Random seeds are set for Python, NumPy, and PyTorch. Generated files are written to the user-specified `--output-dir`.

The original notebook is kept in `notebooks/` for transparency, while `src/surrogate_benchmark.py` is the recommended entry point for reproducible runs.
