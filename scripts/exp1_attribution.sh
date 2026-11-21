#!/usr/bin/env bash
# Exp 1 (attribution): legacy MM-TSFlib fusion (1-w) f(A) + w (norm_H(G(text)) + B)
# with B and/or the text term removed. Legacy code is untouched; the ablations are
# applied by revised_exp/legacy_ablation.py.
#
# Every knob is an environment variable, e.g.
#   ROOT=./data/Algriculture DATA=US_RetailBroilerComposite_Month.csv \
#   MODELS="DLinear iTransformer" HORIZONS="6" SEQ_LEN=8 LABEL_LEN=4 \
#   EXP_TAG=pipeline bash scripts/exp1_attribution.sh
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1  # tracked __pycache__ files would otherwise dirty the tree

PYTHON=${PYTHON:-"uv run python"}
ROOT=${ROOT:-./data/Algriculture}   # no trailing slash: run.py parses the domain with a regex
DATA=${DATA:-US_RetailBroilerComposite_Month.csv}
MODELS=${MODELS:-"DLinear iTransformer"}
HORIZONS=${HORIZONS:-"6 8 10 12"}
SEQ_LEN=${SEQ_LEN:-8}
LABEL_LEN=${LABEL_LEN:-4}
SEEDS=${SEEDS:-2021}
W=${W:-0.1}
TEXT_LEN=${TEXT_LEN:-4}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
EXP_TAG=${EXP_TAG:-exp1}
MODES=${MODES:-"unimodal prior_only text_only text_null full full_null"}
EXTRA_ARGS=${EXTRA_ARGS:-}

domain=$(basename "$ROOT")
mkdir -p notes/raw

for seed in $SEEDS; do
  for model in $MODELS; do
    for H in $HORIZONS; do
      for mode in $MODES; do
        echo "[${EXP_TAG}] ${domain} ${model} L=${SEQ_LEN} H=${H} seed=${seed} legacy/${mode}"
        # shellcheck disable=SC2086  # PYTHON and EXTRA_ARGS are intentionally word-split
        $PYTHON -u run.py --task_name long_term_forecast --is_training 1 \
          --root_path "$ROOT" --data_path "$DATA" --model_id "${domain}_${seed}_${SEQ_LEN}_${H}" \
          --model "$model" --data custom --features M \
          --seq_len "$SEQ_LEN" --label_len "$LABEL_LEN" --pred_len "$H" --des Exp --seed "$seed" \
          --text_len "$TEXT_LEN" --prompt_weight "$W" --pool_type avg --llm_model BERT --use_fullmodel 0 \
          --train_epochs "$TRAIN_EPOCHS" --num_workers 0 \
          --fusion_mode legacy --ablation_mode "$mode" --exp_tag "$EXP_TAG" \
          --save_name "notes/raw/${EXP_TAG}_${domain}.txt" $EXTRA_ARGS
      done
    done
  done
done
