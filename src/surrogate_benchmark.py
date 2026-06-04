"""Reproducible benchmark for finite-sample suboptimality certificates.

This script is a cleaned, command-line version of the uploaded notebook.
It removes Colab-specific paths and writes outputs into a local results folder.
"""

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ============================================================
# Default config; can be overridden from the command line.
# ============================================================
SEED = 123
N_TRAIN = 10_000
N_PROXY_SEARCH = 1_000_000
N_CALIB = 1_000
EPOCHS = 200
BATCH_SIZE = 512
LR = 5e-4
HIDDEN = 128
DEPTH = 3
SEARCH_CHUNK = 50_000
CSV_PATH = "results/surrogate_benchmark_results.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# ============================================================
# Problem definition
# SFU functions are minimization benchmarks g(x).
# We convert to maximization f(x) = -g(x), matching your project.
#
# This replacement list chooses 20 relatively smooth functions.
# It intentionally avoids highly oscillatory / "wiggly near optimum"
# many-local-minima functions such as Ackley, Rastrigin, Drop-Wave,
# Schwefel, Shubert, Eggholder, Holder Table, etc.
# ============================================================
@dataclass
class Problem:
    name: str
    dim: int
    bounds: np.ndarray
    g: Callable[[torch.Tensor], torch.Tensor]
    x_star: np.ndarray
    notes: str = ""

    def f(self, X: torch.Tensor) -> torch.Tensor:
        return -self.g(X)

    def true_opt_value(self) -> float:
        x = torch.tensor(self.x_star, dtype=torch.float32, device=device).view(1, -1)
        return float(self.f(x).detach().cpu().item())


def bounds_same(dim, lo, hi):
    return np.array([[lo, hi]] * dim, dtype=np.float32)


# ============================================================
# Smooth / relatively non-wiggly SFU minimization objectives g(x)
# Vectorized over rows of X.
# ============================================================

def g_sphere(X):
    return torch.sum(X**2, dim=1)


def g_sum_squares(X):
    i = torch.arange(1, X.shape[1] + 1, device=X.device, dtype=X.dtype)
    return torch.sum(i * X**2, dim=1)


def g_rotated_hyper_ellipsoid(X):
    # g(x) = sum_{i=1}^d sum_{j=1}^i x_j^2
    cumsum_sq = torch.cumsum(X**2, dim=1)
    return torch.sum(cumsum_sq, dim=1)


def g_sum_different_powers(X):
    # g(x) = sum_i |x_i|^{i+1}
    i = torch.arange(2, X.shape[1] + 2, device=X.device, dtype=X.dtype)
    return torch.sum(torch.abs(X) ** i, dim=1)


def g_trid(X):
    # g(x) = sum_i (x_i - 1)^2 - sum_{i=2}^d x_i x_{i-1}
    return torch.sum((X - 1.0)**2, dim=1) - torch.sum(X[:, 1:] * X[:, :-1], dim=1)


def g_booth(X):
    x, y = X[:, 0], X[:, 1]
    return (x + 2*y - 7)**2 + (2*x + y - 5)**2


def g_matyas(X):
    x, y = X[:, 0], X[:, 1]
    return 0.26 * (x**2 + y**2) - 0.48 * x * y


def g_mccormick(X):
    x, y = X[:, 0], X[:, 1]
    return torch.sin(x + y) + (x - y)**2 - 1.5*x + 2.5*y + 1.0


def g_power_sum(X):
    # Standard 4D Power Sum with b = (8, 18, 44, 114)
    # Global minimizer: (1, 2, 2, 3)
    b = torch.tensor([8.0, 18.0, 44.0, 114.0], device=X.device, dtype=X.dtype)
    vals = []
    for k in range(1, 5):
        vals.append(torch.sum(X**k, dim=1))
    V = torch.stack(vals, dim=1)
    return torch.sum((V - b)**2, dim=1)


def g_zakharov(X):
    i = torch.arange(1, X.shape[1] + 1, device=X.device, dtype=X.dtype)
    s1 = torch.sum(X**2, dim=1)
    s2 = torch.sum(0.5 * i * X, dim=1)
    return s1 + s2**2 + s2**4


def g_three_hump_camel(X):
    x, y = X[:, 0], X[:, 1]
    return 2*x**2 - 1.05*x**4 + (x**6)/6.0 + x*y + y**2


def g_six_hump_camel(X):
    x, y = X[:, 0], X[:, 1]
    return (4 - 2.1*x**2 + (x**4)/3.0) * x**2 + x*y + (-4 + 4*y**2) * y**2


def g_dixon_price(X):
    # g(x) = (x1 - 1)^2 + sum_{i=2}^d i (2 x_i^2 - x_{i-1})^2
    d = X.shape[1]
    i = torch.arange(2, d + 1, device=X.device, dtype=X.dtype)
    return (X[:, 0] - 1.0)**2 + torch.sum(
        i * (2.0 * X[:, 1:]**2 - X[:, :-1])**2,
        dim=1,
    )


def dixon_price_x_star(dim):
    # x_i = 2^{-(2^i - 2) / 2^i}, with i = 1,...,d
    xs = []
    for i in range(1, dim + 1):
        xs.append(2.0 ** (-(2.0**i - 2.0) / (2.0**i)))
    return np.array(xs, dtype=np.float32)


def g_rosenbrock(X):
    return torch.sum(
        100.0 * (X[:, 1:] - X[:, :-1]**2)**2 + (X[:, :-1] - 1.0)**2,
        dim=1,
    )


def g_beale(X):
    x, y = X[:, 0], X[:, 1]
    return (
        (1.5 - x + x*y)**2
        + (2.25 - x + x*y**2)**2
        + (2.625 - x + x*y**3)**2
    )


def g_branin(X):
    x1, x2 = X[:, 0], X[:, 1]
    a = 1.0
    b = 5.1 / (4.0 * math.pi**2)
    c = 5.0 / math.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * math.pi)
    return a * (x2 - b*x1**2 + c*x1 - r)**2 + s * (1.0 - t) * torch.cos(x1) + s


def g_colville(X):
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    return (
        100.0 * (x1**2 - x2)**2
        + (x1 - 1.0)**2
        + (x3 - 1.0)**2
        + 90.0 * (x3**2 - x4)**2
        + 10.1 * ((x2 - 1.0)**2 + (x4 - 1.0)**2)
        + 19.8 * (x2 - 1.0) * (x4 - 1.0)
    )


def g_goldstein_price(X):
    x, y = X[:, 0], X[:, 1]
    a = 1 + (x + y + 1)**2 * (
        19 - 14*x + 3*x**2 - 14*y + 6*x*y + 3*y**2
    )
    b = 30 + (2*x - 3*y)**2 * (
        18 - 32*x + 12*x**2 + 48*y - 36*x*y + 27*y**2
    )
    return a * b


def g_powell(X):
    # Standard 4D Powell function
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    return (
        (x1 + 10.0*x2)**2
        + 5.0 * (x3 - x4)**2
        + (x2 - 2.0*x3)**4
        + 10.0 * (x1 - x4)**4
    )


def g_styblinski_tang(X):
    return 0.5 * torch.sum(X**4 - 16.0 * X**2 + 5.0 * X, dim=1)


def make_problems() -> List[Problem]:
    problems = [
        # ----------------------------
        # Bowl-shaped / very smooth
        # ----------------------------
        Problem(
            "Sphere-3D",
            3,
            bounds_same(3, -5.12, 5.12),
            g_sphere,
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            notes="very smooth convex bowl",
        ),
        Problem(
            "SumSquares-3D",
            3,
            bounds_same(3, -10.0, 10.0),
            g_sum_squares,
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            notes="smooth weighted convex bowl",
        ),
        Problem(
            "RotatedHyperEllipsoid-3D",
            3,
            bounds_same(3, -65.536, 65.536),
            g_rotated_hyper_ellipsoid,
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            notes="smooth convex quadratic",
        ),
        Problem(
            "SumDifferentPowers-3D",
            3,
            bounds_same(3, -1.0, 1.0),
            g_sum_different_powers,
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            notes="smooth-ish nonoscillatory bowl",
        ),
        Problem(
            "Trid-3D",
            3,
            bounds_same(3, -9.0, 9.0),
            g_trid,
            np.array([3.0, 4.0, 3.0], dtype=np.float32),
            notes="smooth quadratic with nonzero optimum",
        ),

        # ----------------------------
        # Plate-shaped / smooth low-dimensional
        # ----------------------------
        Problem(
            "Booth-2D",
            2,
            bounds_same(2, -10.0, 10.0),
            g_booth,
            np.array([1.0, 3.0], dtype=np.float32),
            notes="smooth quadratic",
        ),
        Problem(
            "Matyas-2D",
            2,
            bounds_same(2, -10.0, 10.0),
            g_matyas,
            np.array([0.0, 0.0], dtype=np.float32),
            notes="smooth quadratic",
        ),
        Problem(
            "McCormick-2D",
            2,
            np.array([[-1.5, 4.0], [-3.0, 4.0]], dtype=np.float32),
            g_mccormick,
            np.array([-0.54719, -1.54719], dtype=np.float32),
            notes="mostly smooth, mild sine term, not highly wiggly",
        ),
        Problem(
            "PowerSum-4D",
            4,
            bounds_same(4, 0.0, 4.0),
            g_power_sum,
            np.array([1.0, 2.0, 2.0, 3.0], dtype=np.float32),
            notes="smooth polynomial system",
        ),
        Problem(
            "Zakharov-3D",
            3,
            bounds_same(3, -5.0, 10.0),
            g_zakharov,
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            notes="smooth nonoscillatory polynomial",
        ),

        # ----------------------------
        # Valley-shaped / smooth basins
        # ----------------------------
        Problem(
            "ThreeHumpCamel-2D",
            2,
            bounds_same(2, -5.0, 5.0),
            g_three_hump_camel,
            np.array([0.0, 0.0], dtype=np.float32),
            notes="smooth polynomial valley",
        ),
        Problem(
            "SixHumpCamel-2D",
            2,
            np.array([[-3.0, 3.0], [-2.0, 2.0]], dtype=np.float32),
            g_six_hump_camel,
            np.array([0.089842, -0.712656], dtype=np.float32),
            notes="two global optima; smooth polynomial, stores one optimum",
        ),
        Problem(
            "DixonPrice-4D",
            4,
            bounds_same(4, -10.0, 10.0),
            g_dixon_price,
            dixon_price_x_star(4),
            notes="smooth curved valley",
        ),
        Problem(
            "Rosenbrock-3D",
            3,
            bounds_same(3, -5.0, 10.0),
            g_rosenbrock,
            np.array([1.0, 1.0, 1.0], dtype=np.float32),
            notes="smooth banana valley; no local wiggle at optimum",
        ),

        # ----------------------------
        # Other smooth benchmark functions
        # ----------------------------
        Problem(
            "Beale-2D",
            2,
            bounds_same(2, -4.5, 4.5),
            g_beale,
            np.array([3.0, 0.5], dtype=np.float32),
            notes="smooth polynomial/rational-style basin",
        ),
        Problem(
            "Branin-2D",
            2,
            np.array([[-5.0, 10.0], [0.0, 15.0]], dtype=np.float32),
            g_branin,
            np.array([-math.pi, 12.275], dtype=np.float32),
            notes="three global optima; smooth local basin, stores one optimum",
        ),
        Problem(
            "Colville-4D",
            4,
            bounds_same(4, -10.0, 10.0),
            g_colville,
            np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            notes="smooth 4D polynomial valley",
        ),
        Problem(
            "GoldsteinPrice-2D",
            2,
            bounds_same(2, -2.0, 2.0),
            g_goldstein_price,
            np.array([0.0, -1.0], dtype=np.float32),
            notes="smooth polynomial, not sinusoidally wiggly",
        ),
        Problem(
            "Powell-4D",
            4,
            np.array([[-4.0, 5.0]] * 4, dtype=np.float32),
            g_powell,
            np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            notes="smooth-ish quartic valley",
        ),
        Problem(
            "StyblinskiTang-2D",
            2,
            bounds_same(2, -5.0, 5.0),
            g_styblinski_tang,
            np.array([-2.903534, -2.903534], dtype=np.float32),
            notes="smooth polynomial; multiple local minima but no local oscillation at optimum",
        ),
    ]

    assert len(problems) == 20
    return problems


# ============================================================
# Surrogate model
# ============================================================
class MLP(nn.Module):
    def __init__(self, dim, hidden=128, depth=3):
        super().__init__()
        layers = []
        in_dim = dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.SiLU())
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def sample_uniform(problem: Problem, n: int) -> torch.Tensor:
    b = torch.tensor(problem.bounds, dtype=torch.float32, device=device)
    lo, hi = b[:, 0], b[:, 1]
    return lo + (hi - lo) * torch.rand(n, problem.dim, device=device)


def normalize_x(problem: Problem, X: torch.Tensor) -> torch.Tensor:
    b = torch.tensor(problem.bounds, dtype=torch.float32, device=X.device)
    lo, hi = b[:, 0], b[:, 1]
    return 2.0 * (X - lo) / (hi - lo) - 1.0


def train_surrogate(problem: Problem):
    X = sample_uniform(problem, N_TRAIN)
    y = problem.f(X).detach()

    Xn = normalize_x(problem, X).detach()
    y_mean = y.mean()
    y_std = y.std().clamp_min(1e-8)
    yn = ((y - y_mean) / y_std).detach()

    model = MLP(problem.dim, hidden=HIDDEN, depth=DEPTH).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    n = Xn.shape[0]
    model.train()

    for ep in range(EPOCHS):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb = Xn[idx]
            yb = yn[idx]

            pred = model(xb)
            loss = loss_fn(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    return {"model": model, "y_mean": y_mean.detach(), "y_std": y_std.detach()}


@torch.no_grad()
def predict_surrogate(problem: Problem, fit, X: torch.Tensor) -> torch.Tensor:
    Xn = normalize_x(problem, X)
    yhat_n = fit["model"](Xn)
    return yhat_n * fit["y_std"] + fit["y_mean"]


@torch.no_grad()
def optimize_surrogate_by_random_search(problem: Problem, fit):
    remaining = N_PROXY_SEARCH
    best_yhat = -float("inf")
    best_x = None

    while remaining > 0:
        m = min(SEARCH_CHUNK, remaining)
        X = sample_uniform(problem, m)
        yhat = predict_surrogate(problem, fit, X)

        idx = int(torch.argmax(yhat).item())
        val = float(yhat[idx].detach().cpu().item())

        if val > best_yhat:
            best_yhat = val
            best_x = X[idx].detach().clone()

        remaining -= m

    return best_x, best_yhat


def conformal_upper_quantile(residuals: np.ndarray, alpha: float) -> float:
    """
    One-sided split-conformal upper quantile.
    residuals are R_i = f(x_i) - fhat(x_i).

    q_alpha = R_(ceil((n+1)(1-alpha))).
    """
    r = np.sort(np.asarray(residuals, dtype=np.float64))
    n = len(r)
    k = int(math.ceil((n + 1) * (1 - alpha)))

    if k > n:
        return float("inf")

    return float(r[k - 1])


@torch.no_grad()
def calibrate_and_evaluate(problem: Problem, fit, x_proxy: torch.Tensor, yhat_proxy: float):
    f_proxy = float(problem.f(x_proxy.view(1, -1)).detach().cpu().item())
    true_f_star = problem.true_opt_value()

    actual_gap = max(0.0, true_f_star - f_proxy)

    Xc = sample_uniform(problem, N_CALIB)
    f_c = problem.f(Xc)
    fhat_c = predict_surrogate(problem, fit, Xc)

    residuals = (f_c - fhat_c).detach().cpu().numpy()
    abs_errors = np.abs(residuals)

    q95 = conformal_upper_quantile(residuals, alpha=0.05)
    q90 = conformal_upper_quantile(residuals, alpha=0.10)

    R_pred = f_proxy - yhat_proxy

    cert95 = q95 - R_pred
    cert90 = q90 - R_pred

    return {
        "test_function_name": problem.name,
        "dim": problem.dim,

        "true_optimal_x": json.dumps([float(v) for v in problem.x_star]),
        "true_optimal_value_f_max": true_f_star,
        "original_min_value_g": -true_f_star,

        "proxy_optimal_obj_fhat": yhat_proxy,
        "proxy_optimal_x": json.dumps([float(v) for v in x_proxy.detach().cpu().numpy().tolist()]),
        "true_obj_at_proxy_x_f": f_proxy,

        "actual_suboptimality_gap": actual_gap,
        "R_pred_f_minus_fhat_at_proxy": R_pred,

        "proxy_error_residual_q95_alpha_0.05": q95,
        "proxy_error_residual_q90_alpha_0.10": q90,

        "abs_proxy_error_q95_diagnostic": float(np.quantile(abs_errors, 0.95)),
        "abs_proxy_error_q90_diagnostic": float(np.quantile(abs_errors, 0.90)),

        "certificate_upper_bound_95": cert95,
        "certificate_upper_bound_90": cert90,

        "gap_beyond_95_certificate": bool(actual_gap > cert95 + 1e-10),
        "gap_beyond_90_certificate": bool(actual_gap > cert90 + 1e-10),

        "notes": problem.notes,
    }


# ============================================================
# Main experiment
# ============================================================
def run_all(max_problems=None):
    rows = []
    problems = make_problems()
    if max_problems is not None:
        problems = problems[:max_problems]
    start_all = time.time()

    for j, problem in enumerate(problems, start=1):
        print(f"\n[{j:02d}/{len(problems)}] {problem.name}")
        t0 = time.time()

        fit = train_surrogate(problem)
        x_proxy, yhat_proxy = optimize_surrogate_by_random_search(problem, fit)
        row = calibrate_and_evaluate(problem, fit, x_proxy, yhat_proxy)
        rows.append(row)

        print(f"  proxy x={row['proxy_optimal_x']}")
        print(f"  fhat(proxy)={row['proxy_optimal_obj_fhat']:.6g}")
        print(f"  f(proxy)={row['true_obj_at_proxy_x_f']:.6g}")
        print(f"  true f*={row['true_optimal_value_f_max']:.6g}")
        print(f"  gap={row['actual_suboptimality_gap']:.6g}")
        print(f"  q95={row['proxy_error_residual_q95_alpha_0.05']:.6g}, q90={row['proxy_error_residual_q90_alpha_0.10']:.6g}")
        print(f"  cert95={row['certificate_upper_bound_95']:.6g}, cert90={row['certificate_upper_bound_90']:.6g}")
        print(f"  fail95={row['gap_beyond_95_certificate']}, fail90={row['gap_beyond_90_certificate']}")
        print(f"  elapsed={time.time() - t0:.1f}s")

        pd.DataFrame(rows).to_csv(CSV_PATH, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)

    print("\nSaved:", CSV_PATH)
    print(f"Total elapsed: {(time.time() - start_all) / 60:.1f} minutes")

    failures = df[df["gap_beyond_95_certificate"] | df["gap_beyond_90_certificate"]].copy()

    print("\nCases where the true suboptimality gap goes beyond the certificate:")
    if len(failures) == 0:
        print("No failures found.")
    else:
        display_cols = [
            "test_function_name",
            "actual_suboptimality_gap",
            "certificate_upper_bound_95",
            "certificate_upper_bound_90",
            "gap_beyond_95_certificate",
            "gap_beyond_90_certificate",
            "proxy_optimal_x",
            "true_optimal_x",
        ]

        try:
            from IPython.display import display
            display(failures[display_cols])
        except Exception:
            print(failures[display_cols].to_string(index=False))

    return df, failures




def save_overestimation_diagnostic(df: pd.DataFrame, output_dir: Path) -> None:
    """Save the simple overestimation diagnostic from the notebook."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["overestimation"] = df["proxy_optimal_obj_fhat"] - df["true_obj_at_proxy_x_f"]
    cols = ["test_function_name", "proxy_optimal_obj_fhat", "true_obj_at_proxy_x_f", "overestimation"]
    df[cols].to_csv(output_dir / "overestimation_diagnostic.csv", index=False)

    num_overestimates = int((df["overestimation"] > 0).sum())
    total = int(len(df))
    percentage = 100.0 * num_overestimates / max(total, 1)
    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"device: {device}\n")
        f.write(f"proxy overestimated true value in {num_overestimates}/{total} cases ({percentage:.1f}%).\n")
        f.write(f"95% certificate failures: {int(df['gap_beyond_95_certificate'].sum())}/{total}\n")
        f.write(f"90% certificate failures: {int(df['gap_beyond_90_certificate'].sum())}/{total}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run surrogate optimization certificate benchmarks.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for CSV outputs.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-proxy-search", type=int, default=N_PROXY_SEARCH)
    parser.add_argument("--n-calib", type=int, default=N_CALIB)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--search-chunk", type=int, default=SEARCH_CHUNK)
    parser.add_argument("--max-problems", type=int, default=None, help="Optional quick-test limit on number of benchmark functions.")
    return parser.parse_args()


def apply_args(args: argparse.Namespace) -> None:
    global SEED, N_TRAIN, N_PROXY_SEARCH, N_CALIB, EPOCHS, BATCH_SIZE, LR, HIDDEN, DEPTH, SEARCH_CHUNK, CSV_PATH
    SEED = args.seed
    N_TRAIN = args.n_train
    N_PROXY_SEARCH = args.n_proxy_search
    N_CALIB = args.n_calib
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    LR = args.lr
    HIDDEN = args.hidden
    DEPTH = args.depth
    SEARCH_CHUNK = args.search_chunk
    args.output_dir.mkdir(parents=True, exist_ok=True)
    CSV_PATH = str(args.output_dir / "surrogate_benchmark_results.csv")
    set_seed(SEED)


def main() -> None:
    args = parse_args()
    apply_args(args)
    print("device:", device)
    print("writing outputs to:", args.output_dir)
    df, failures = run_all(max_problems=args.max_problems)
    save_overestimation_diagnostic(df, args.output_dir)
    print("\nFinished.")
    print("Results:", CSV_PATH)
    print("Diagnostics:", args.output_dir / "overestimation_diagnostic.csv")
    print("Summary:", args.output_dir / "summary.txt")


if __name__ == "__main__":
    main()
