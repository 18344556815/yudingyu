# SMLDR

Model implementation and processed datasets for SMLDR, a controllable diversified
sequential recommendation framework with personalized exploration weights.

## Contents

```text
smldr.py                  Core SMLDR model implementations
requirements.txt          Model dependencies
data/
  movie_shared_811.zip     Processed ML-1M benchmark
  anime_d3rec_811.zip      Processed Anime benchmark
  game_d3rec_c20_811.zip    Processed Steam Game benchmark
  manifest.json           Dataset statistics and SHA-256 checksums
```

This minimal release contains the model and processed data. Training runners,
validation-selection scripts, reranking baselines, and standalone metrics are
available in the [previous full experiment snapshot](https://github.com/18344556815/yudingyu/tree/2cf0b8bd96f0287300c32192f18e0c5c9773d226).

## Model

`smldr.py` includes the following RecBole-based implementations:

- `SMLDRSASRecTransfer`: SASRec backbone.
- `SMLDRBERT4RecTransfer`: BERT4Rec backbone.
- `SMLDRGRU4RecTransfer`: GRU4Rec backbone.

The shared model implements personalized exploration weights, target category
distributions, dual-branch encoding, complementary gating, joint training losses,
and standardized score fusion. Each class retains `calculate_loss(interaction)`
and `full_sort_predict(interaction)` for integration into a training/evaluation
pipeline. The class bodies and sequence-index helper are unchanged from the full
snapshot; only the experiment orchestration and imports were removed.

Install the dependencies in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
```

Choose a PyTorch build compatible with your CUDA environment if using a GPU.
The dependency list is not an exact lock of the original training environment.

Import the required model class in your own pipeline:

```python
from smldr import SMLDRSASRecTransfer

# config and dataset are prepared with RecBole in your own pipeline.
model = SMLDRSASRecTransfer(config, dataset).to(config["device"])
```

Dataset configuration must load the provided item-category field `class` and
the sequential interaction fields. Preserve the original item mapping and model
configuration when loading a saved state dictionary.

### Personalized inference

Personalized `w_u` is retained by default (`inference_use_wu=True`). Fusion uses

```text
final_score = standardized_accuracy_score
              + final_div_weight * w_u * standardized_diversity_score
```

To apply an inference coefficient chosen on validation data after loading the
trained model in your pipeline:

```python
model.inference_use_wu = True
model.final_div_weight = selected_lambda_f
model.eval()
```

`selected_lambda_f` is supplied by the caller. This model module does not perform
validation selection itself. The previous full experiment snapshot contains the
selector that maximizes validation `AlphaNDCG@20`, saves the choice, and then
evaluates that choice once on test data with personalized `w_u` enabled.

## Processed datasets

| Dataset archive | Users | Items | Categories | Maximum history length |
|---|---:|---:|---:|---:|
| [ML-1M](data/movie_shared_811.zip) | 5,148 | 2,380 | 18 | 200 |
| [Anime](data/anime_d3rec_811.zip) | 10,716 | 3,881 | 21 | 100 |
| [Steam Game](data/game_d3rec_c20_811.zip) | 31,572 | 6,070 | 12 | 200 |

Statistics come from the processed benchmark metadata. All three benchmarks
record an 8:1:1 split. Anime records `order_mode=d3rec`, which follows its original
preprocessing order rather than guaranteeing chronological ordering.

Extract from the repository root:

```bash
python -m zipfile -e data/movie_shared_811.zip .
python -m zipfile -e data/anime_d3rec_811.zip .
python -m zipfile -e data/game_d3rec_c20_811.zip .
```

Each archive creates `datasets/<dataset>/` containing `.train.inter`,
`.valid.inter`, `.test.inter`, `.item`, and `.stats.json` files. Retain these splits
and dataset identifiers. The ZIP files and all 12 interaction/item files are
unchanged from the preceding full release; checksums are in `data/manifest.json`.

## Sources and verification

Backbones are imported from [RecBole](https://github.com/RUCAIBox/RecBole).
Dataset conversion followed the previously prepared
[D3Rec-aligned benchmark](https://github.com/c0natus/D3Rec); this minimal version
does not include third-party preprocessing source code.

MovieLens source: [ML-1M](https://grouplens.org/datasets/movielens/1m/).
Its [original README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)
governs dataset use and requires separate permission for redistribution.
The precise upstream versions and redistribution terms of the local Anime and
Steam benchmarks remain to be confirmed. Inclusion here does not grant additional
dataset rights. No license has been selected for the original SMLDR code.

The extraction was checked for Python syntax, unresolved internal dependencies,
and equivalence of all model classes to the full snapshot. All three archives
and 12 item/interaction files passed their recorded SHA-256 checksums. GPU
training/inference and an exact environment lock have not been revalidated.
