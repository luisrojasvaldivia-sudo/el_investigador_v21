#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
export ANTIDIO_MAX_DELTA=16
python3 experiments/exp3_qd.py 7 10 120 30 - 0 "" genotype > data/processed/exp3_N7.log 2>&1
python3 experiments/exp3_qd.py 7 10 120 30 - 0 "" proposal > data/processed/exp3_N7_prop.log 2>&1
export ANTIDIO_MAX_DELTA=12
python3 experiments/exp3_qd.py 10 30 80 20 - 0 "" genotype > data/processed/exp3_N10.log 2>&1
python3 experiments/exp3_qd.py 10 30 80 20 - 0 "" proposal > data/processed/exp3_N10_prop.log 2>&1
echo RERUN_DONE
