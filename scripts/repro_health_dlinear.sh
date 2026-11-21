#!/usr/bin/env bash
# Reproduce Time-MMD Health (US), DLinear, H = 12/24/36/48
#   paper MSE  uni 2.37 2.61 2.50 2.48 | multi 1.62 1.67 1.68 1.78
# with the shipped week_health.sh settings (w=0.1, text_len=4, BERT, avg pooling,
# no --freq). L is ambiguous: the script uses 24, paper App. K.4 says 36 for weekly
# data, so both are run.
set -euo pipefail
cd "$(dirname "$0")/.."

for L in 24 36; do
  ROOT=./data/Public_Health DATA=US_FLURATIO_Week.csv MODELS=DLinear HORIZONS="12 24 36 48" \
  SEQ_LEN=$L LABEL_LEN=$((L / 2)) SEEDS="${SEEDS:-2021}" MODES="unimodal full" EXP_TAG=repro \
    bash scripts/exp1_attribution.sh
done
