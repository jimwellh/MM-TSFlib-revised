#!/usr/bin/env bash
# Exp 2 (correct reproduction): unimodal baseline vs y = f(A) + G(text, A), trained
# either as fitResidual (f frozen in stage 2) or fitFull (joint), each with a
# zero-text control that keeps G's capacity but removes the text content.
#
# Same environment knobs as scripts/exp1_attribution.sh, plus VARIANTS
# ("fusion_mode:ablation_mode" pairs).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

PYTHON=${PYTHON:-"uv run python"}
ROOT=${ROOT:-./data/Algriculture}
DATA=${DATA:-US_RetailBroilerComposite_Month.csv}
MODELS=${MODELS:-"DLinear iTransformer"}
HORIZONS=${HORIZONS:-"6 8 10 12"}
SEQ_LEN=${SEQ_LEN:-8}
LABEL_LEN=${LABEL_LEN:-4}
SEEDS=${SEEDS:-2021}
TEXT_LEN=${TEXT_LEN:-4}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
EXP_TAG=${EXP_TAG:-exp2}
VARIANTS=${VARIANTS:-"legacy:unimodal fit_residual:full fit_residual:zero_text fit_full:full fit_full:zero_text"}
EXTRA_ARGS=${EXTRA_ARGS:-}

domain=$(basename "$ROOT")
mkdir -p notes/raw

for seed in $SEEDS; do
  for model in $MODELS; do
    for H in $HORIZONS; do
      for variant in $VARIANTS; do
        fusion=${variant%%:*}
        ablation=${variant##*:}
        echo "[${EXP_TAG}] ${domain} ${model} L=${SEQ_LEN} H=${H} seed=${seed} ${fusion}/${ablation}"
        # shellcheck disable=SC2086
        $PYTHON -u run.py --task_name long_term_forecast --is_training 1 \
          --root_path "$ROOT" --data_path "$DATA" --model_id "${domain}_${seed}_${SEQ_LEN}_${H}" \
          --model "$model" --data custom --features M \
          --seq_len "$SEQ_LEN" --label_len "$LABEL_LEN" --pred_len "$H" --des Exp --seed "$seed" \
          --text_len "$TEXT_LEN" --prompt_weight 0 --pool_type avg --llm_model BERT --use_fullmodel 0 \
          --train_epochs "$TRAIN_EPOCHS" --num_workers 0 \
          --fusion_mode "$fusion" --ablation_mode "$ablation" --exp_tag "$EXP_TAG" \
          --save_name "notes/raw/${EXP_TAG}_${domain}.txt" $EXTRA_ARGS
      done
    done
  done
done
