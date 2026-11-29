# Training and evaluation entry points

Run from the repository root after extracting the data and installing dependencies.

| Script | Purpose |
|---|---|
| `run_smldr_framework_mmr_dpp_unified.py` | Train/evaluate SMLDR and baseline, MMR, and DPP methods |
| `select_smldr_final_div_weight_on_valid.py` | Select inference lambda_f on validation data, then optionally evaluate test once |
| `infer_smldr_final_div_weight_sweep.py` | Evaluate a prespecified test control curve; does not select lambda_f on validation |
| `test_select_smldr_final_div_weight_on_valid.py` | Regression checks for validation/test separation and inference defaults |

All three experiment entry points keep personalized `w_u` enabled at inference
by default. `--enable-inference-wu` makes this explicit. The opposite flag is
available only when intentionally running an ablation.

The selector uses validation `AlphaNDCG@20` by default, saves the validation sweep
and selection record before testing, and tests only the chosen coefficient.
Use `--validation-only` to stop before testing. Pass training settings matching
the checkpoint and a separate `--training-final-div-weight`.

The runnable Anime/SASRec example is `scripts/anime_sasrec.sh`.
