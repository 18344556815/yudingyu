#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-valid}"
mkdir -p recstest/SMLDR/results
common=(--dataset anime_d3rec_811 --backbone SASRec --seed 2024
  --max-item-list-length 100 --learning-rate 0.001
  --train-batch-size 2048 --eval-batch-size 1024 --gpu-id 0 --use-gpu
  --lambda-acc-calibration 1 --lambda-diversity 1 --lambda-aux-cat 0.5
  --tau-kl 1 --div-rank-tau 1 --dispersion-weight 0.5 --div-topk 10 --div-window 10
  --wt-mode entropy --entropy-center 0.65 --entropy-temperature 0.15
  --target-uniform-mix 0.35 --candidate-union-topk 20 --candidate-topk 50)
if [[ "$mode" == train ]]; then
  python -u D3Rec/tools/run_smldr_framework_mmr_dpp_unified.py "${common[@]}" \
    --methods framework --epochs 100 --final-div-weight 0.25 \
    --output recstest/SMLDR/results/anime_sasrec_training.csv
elif [[ "$mode" == valid || "$mode" == select-and-test ]]; then
  checkpoint="${2:?Pass the trained checkpoint path as the second argument}"
  extra=()
  if [[ "$mode" == valid ]]; then extra+=(--validation-only); fi
  python -u D3Rec/tools/select_smldr_final_div_weight_on_valid.py "${common[@]}" \
    --checkpoint "$checkpoint" --training-final-div-weight 0.25 \
    --weights 0.005 0.01 0.05 0.10 0.25 0.30 0.35 0.40 0.50 0.60 \
    --disable-inference-wu --selection-metric AlphaNDCG@20 "${extra[@]}" \
    --output "recstest/SMLDR/results/anime_sasrec_${mode}.csv"
else
  echo 'Usage: bash scripts/anime_sasrec.sh {train|valid|select-and-test} [checkpoint]' >&2
  exit 2
fi
