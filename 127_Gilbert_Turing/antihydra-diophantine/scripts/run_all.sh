#!/usr/bin/env bash
# Full pipeline. Exhaustive N=7 takes ~1 h on 2 cores; N=10 searches ~1 h.
set -e
cd "$(dirname "$0")/.."
python3 -m pytest -q tests
python3 experiments/exp1_antihydra_stats.py 300000
python3 experiments/exp2_exhaustive_N7.py
python3 experiments/exp2b_seed_cache.py
python3 experiments/exp3_qd.py 7 10 120 30
python3 experiments/exp4_surrogate.py
python3 experiments/exp3_qd.py 10 30 120 30
python3 experiments/exp4_surrogate.py
python3 experiments/exp3_qd.py 10 30 120 30 data/processed/surrogate_mlp.pkl
python3 experiments/exp5_figures.py
