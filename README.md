# SMLDR

Research implementation of SMLDR, a controllable diversified sequential
recommendation framework with personalized exploration weights.

## Status

This repository contains the prepared SMLDR source snapshot and the three processed benchmark archives.
Code was copied from the experiment workspace without changing the model equations,
losses, checkpoint loading, or evaluation protocol. GPU reproduction and dependency
locking on the Linux training machine remain to be completed. No checkpoints are included.

Repository: https://github.com/18344556815/yudingyu

## Getting started

```bash
git clone https://github.com/18344556815/yudingyu.git
cd yudingyu
python -m pip install -r requirements.txt
```

Extract the data as described below before running training or evaluation.

## Layout

```text
recstest/SMLDR/   Model, reranking baselines, metrics, and shared evaluation helpers
tools/           Training, validation selection, and inference entry points
preprocessing/   Optional raw-data conversion tools and third-party license
datasets/        Dataset statistics and extracted benchmark files
data/            Three processed benchmark ZIP archives
scripts/         Runnable example and data verification utility
```

The former `D3Rec/` directory has been removed. Use `tools/` for experiments,
`preprocessing/` for optional conversion, and `datasets/` for extracted data.
Dataset identifiers and model module names are unchanged.


- `data/`: processed ML-1M, Anime, and Steam Game archives.
- `recstest/SMLDR/SMLDR_framework_transfer_multibackbone_rejectprior.py`: model and losses.
- `recstest/SMLDR/smldr_transfer_common.py`: data helpers and evaluation.
- `recstest/SMLDR/alpha_ndcg.py`: alpha-NDCG implementation.
- `tools/run_smldr_framework_mmr_dpp_unified.py`: training and baseline runner.
- `tools/select_smldr_final_div_weight_on_valid.py`: validation selection and optional one-time test.
- `tools/infer_smldr_final_div_weight_sweep.py`: test-set control curves.
- `preprocessing/`: optional preprocessing/export utilities and their third-party license.
- `data_manifest.json`: dataset statistics, file sizes and SHA-256 checksums.

The scripts resolve imports and dataset locations relative to the repository root. Run commands from the repository root.

## Environment

Use the environment from the Linux training machine for exact reproduction.
`requirements.txt` lists direct dependencies and is not an experimentally verified
version lock. Export the actual training environment before publishing final results:

```bash
python -m pip freeze > training-environment.txt
```

## Processed data

| Benchmark | Users | Items | Categories | Maximum history length |
|---|---:|---:|---:|---:|
| movie_shared_811 | 5,148 | 2,380 | 18 | 200 |
| anime_d3rec_811 | 10,716 | 3,881 | 21 | 100 |
| game_d3rec_c20_811 | 31,572 | 6,070 | 12 | 200 |

These counts are read from the existing processed dataset metadata, not recomputed
from the raw datasets. All three metadata files specify an 8:1:1 split.
The Anime metadata records `order_mode=d3rec`, which follows its original
preprocessing order rather than guaranteeing chronological ordering.

The processed archives are included in [`data/`](data/):

- [ML-1M](data/movie_shared_811.zip)
- [Anime](data/anime_d3rec_811.zip)
- [Steam Game](data/game_d3rec_c20_811.zip)

Clone the repository or download its ZIP, then run these commands from the repository root:

```bash
python -m zipfile -e data/movie_shared_811.zip .
python -m zipfile -e data/anime_d3rec_811.zip .
python -m zipfile -e data/game_d3rec_c20_811.zip .
python scripts/verify_data.py
```

Each archive extracts into `datasets/<dataset>/` and contains `.train.inter`,
`.valid.inter`, `.test.inter`, `.item`, and statistics. The reorganized archives
preserve all original item and interaction bytes; only directory paths changed.
Do not randomly repartition them. The ZIP archives are tracked in Git; extracted
interaction and item files are ignored. SHA-256 checksums are recorded in
`data_manifest.json`. See `THIRD_PARTY_NOTICES.md` for source and licensing information.

## Training and validation example

An Anime/SASRec example uses the configuration supplied by the authors; it is not
a claim that this setting reproduces every final paper table:

```bash
bash scripts/anime_sasrec.sh train
bash scripts/anime_sasrec.sh valid /path/to/SASRec-checkpoint.pth
bash scripts/anime_sasrec.sh select-and-test /path/to/SASRec-checkpoint.pth
```

The training runner selects its checkpoint using validation Recall@20. The
validation selector uses AlphaNDCG@20 to select the inference fusion coefficient
from the declared grid, writes the selection first, and only then evaluates test
data when `--validation-only` is absent. Do not select a main-result coefficient
from the test sweep. Test sweeps are for reporting the prespecified control curve.

Personalized inference weights are enabled by default. The example explicitly
passes `--enable-inference-wu`, so score fusion uses
`standardized_accuracy_score + lambda_f * w_u * standardized_diversity_score`.
The same personalized setting is used for validation selection and final testing.
The explicit `--disable-inference-wu` option remains available for ablation.
Training fusion strength and inference fusion strength are separate settings.
Pass the actual training hyperparameters
when loading a checkpoint: the validation script checks for mismatches.

Selection writes `<output_stem>_validation_sweep.csv` for all candidate weights
and `<output_stem>_selection.json` for the locked choice and inference settings.
Without `--validation-only`, the requested output CSV contains the single test
result at the selected weight. `InferenceUseWu` / `inference_use_wu` records
whether personalized weights were used.

## Evaluation protocol

The bundled grouped evaluator uses the training-history tail as input. Validation
targets are grouped by user and training items are masked. At test time, targets
are grouped test items and training plus validation items are masked; the sequence
input still uses training history. This is not rolling insertion of test feedback.
Dataset construction uses split files to align item IDs; the selector does not use
test metrics to choose the fusion coefficient.

## Checks

```bash
python tools/test_select_smldr_final_div_weight_on_valid.py
python scripts/verify_data.py
```

The final Linux experiment environment has not been bundled, and GPU reproduction
has not been rerun for this snapshot. See `RELEASE_STATUS.md` for the verification
scope and remaining reproducibility details.
