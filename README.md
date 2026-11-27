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

- `data/`: processed ML-1M, Anime, and Steam Game archives.
- `recstest/SMLDR/SMLDR_framework_transfer_multibackbone_rejectprior.py`: model and losses.
- `recstest/SMLDR/smldr_transfer_common.py`: data helpers and evaluation.
- `recstest/SMLDR/alpha_ndcg.py`: alpha-NDCG implementation.
- `D3Rec/tools/run_smldr_framework_mmr_dpp_unified.py`: training and baseline runner.
- `D3Rec/tools/select_smldr_final_div_weight_on_valid.py`: validation selection and optional one-time test.
- `D3Rec/tools/infer_smldr_final_div_weight_sweep.py`: test-set control curves.
- `D3Rec/tools/export_*`: original preprocessing/export utilities.
- `data_manifest.json`: dataset statistics, file sizes and SHA-256 checksums.

Keep these directory names: the original scripts resolve imports and data relative
to this layout. Run commands from the repository root.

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
The Anime metadata records `order_mode=d3rec`; do not describe all datasets as
timestamp-sorted without checking their preprocessing.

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

Each dataset contains `.train.inter`, `.valid.inter`, `.test.inter`, and `.item`.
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

The example disables inference user weights explicitly (`w_u=1`); history-derived
weights during training are retained. Training fusion strength and inference
fusion strength are separate settings. Pass the actual training hyperparameters
when loading a checkpoint: the validation script checks for mismatches.

## Evaluation protocol

The bundled grouped evaluator uses the training-history tail as input. Validation
targets are grouped by user and training items are masked. At test time, targets
are grouped test items and training plus validation items are masked; the sequence
input still uses training history. This is not rolling insertion of test feedback.
Dataset construction uses split files to align item IDs; the selector does not use
test metrics to choose the fusion coefficient. Preserve this distinction in the paper.

## Checks

```bash
python D3Rec/tools/test_select_smldr_final_div_weight_on_valid.py
python scripts/verify_data.py
```

The final Linux experiment environment has not been bundled, and GPU reproduction
has not been rerun for this snapshot. See `RELEASE_STATUS.md` for the verification
scope and remaining reproducibility details.
