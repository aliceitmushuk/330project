#!/usr/bin/env bash
set -euo pipefail
python src/surrogate_benchmark.py --max-problems 1 --n-train 200 --n-proxy-search 2000 --n-calib 200 --epochs 2 --search-chunk 1000 --output-dir results/quick_test
