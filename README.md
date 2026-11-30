# CoPEx

Model implementation and processed datasets for CoPEx, a controllable diversified
sequential recommendation framework with personalized exploration weights.

## Contents

```text
CoPEx.py                  Core CoPEx model implementations
requirements.txt          Model dependencies
data/
  ML-1M.zip     Processed ML-1M benchmark
  Anime.zip      Processed Anime benchmark
  Steam game.zip    Processed Steam Game benchmark
  manifest.json           Dataset statistics and SHA-256 checksums
```

## Model

`CoPEx.py` includes the following RecBole-based implementations:

- `CoPExSASRecTransfer`: SASRec backbone.
- `CoPExBERT4RecTransfer`: BERT4Rec backbone.

The shared model implements personalized exploration weights, target category
distributions, dual-branch encoding, complementary gating, joint training losses,
and standardized score fusion.

Install the dependencies in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
```

Choose a PyTorch build compatible with your CUDA environment if using a GPU.
The dependency list is not an exact lock of the original training environment.

Apply the paper settings before constructing the RecBole configuration in your
own pipeline:

```python
from recbole.config import Config
from CoPEx import CoPExSASRecTransfer, get_paper_config

paper_settings = get_paper_config("Anime", "SASRec")
config = Config(
    model=CoPExSASRecTransfer,
    dataset=paper_settings["dataset"],
    config_dict=paper_settings,
)
# Prepare dataset with the original benchmark splits and category field in your
# pipeline; dataset loading and training are not implemented in this module.
model = CoPExSASRecTransfer(config, dataset).to(config["device"])
```

Dataset configuration must load the provided item-category field `class` and
the sequential interaction fields. Preserve the original item mapping and model
configuration when loading a saved state dictionary.

### Paper hyperparameters

The settings below follow Section 5.1 (pp. 14-15) of
*Controllable Diversified Sequential Recommendation with Personalized Exploration*.
The paper takes precedence over earlier example commands.

Common settings returned by `get_paper_config` are Adam, learning rate `0.001`,
training batch size `256`, hidden/embedding dimension `64`, `2` Transformer layers,
`2` attention heads, and Top-`20` evaluation. Maximum history length is `200` for
ML-1M and Steam Game and `100` for Anime. Personalized exploration uses normalized
category entropy, and `inference_use_wu=True` retains the user-specific weight.

| Dataset    | Backbone | Calibration |   h0 |   Th |  rho | Training lambda_f | Inference lambda_f |
| ---------- | -------- | ----------: | ---: | ---: | ---: | ----------------: | -----------------: |
| ML-1M      | SASRec   |         2.0 | 0.30 | 0.15 | 0.35 |              0.25 |               0.25 |
| ML-1M      | BERT4Rec |         2.0 | 0.55 | 0.15 | 0.35 |              0.25 |               0.25 |
| Anime      | SASRec   |         1.5 | 0.65 | 0.15 | 0.35 |              0.25 |               0.01 |
| Anime      | BERT4Rec |         1.5 | 0.45 | 0.30 | 0.25 |              0.25 |               0.05 |
| Steam Game | SASRec   |         4.0 | 0.20 | 0.20 | 0.40 |              0.40 |               0.10 |
| Steam Game | BERT4Rec |         4.0 | 0.40 | 0.40 | 0.25 |              0.40 |               0.10 |

The six columns map to `lambda_acc_calibration`, `entropy_center`,
`entropy_temperature`, `target_uniform_mix`, `training_final_div_weight`, and
`inference_final_div_weight`.

Dataset names (`ML-1M`, `Anime`, `Steam Game`) and the original dataset identifiers
are accepted by `get_paper_config`; backbone names are `SASRec` and `BERT4Rec`.
When a published dataset is recognized, omitted framework-specific parameters
also fall back to its paper values inside the model. Explicit configuration
values take precedence, allowing controlled ablations. Always use
`get_paper_config` before creating `Config` to set the backbone and trainer
parameters as well; supplying an older config can override these paper values.

The main-experiment protocol saves the checkpoint with the highest validation
`Recall@20`, fixes its learned parameters, then selects the inference coefficient
by validation `AlphaNDCG@20`.

## Processed datasets

| Dataset archive                          |  Users | Items | Categories | Maximum history length |
| ---------------------------------------- | -----: | ----: | ---------: | ---------------------: |
| [ML-1M](data/ML-1M.zip)                  |  5,148 | 2,380 |         18 |                    200 |
| [Anime](data/Anime.zip)                  | 10,716 | 3,881 |         21 |                    100 |
| [Steam Game](data/Steam%20game.zip)      | 31,572 | 6,070 |         12 |                    200 |

Extract from the repository root:

```bash
python -m zipfile -e "data/ML-1M.zip" .
python -m zipfile -e data/Anime.zip .
python -m zipfile -e "data/Steam game.zip" .
```
