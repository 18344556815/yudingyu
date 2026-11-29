# Optional preprocessing tools

For the published benchmark, use the supplied processed archives in `data/`.
Rebuilding is optional and requires original inputs that are not included.
Run all commands from the repository root.

| Tool | Default input | Benchmark output |
|---|---|---|
| `export_movie_shared_benchmark.py` | `datasets/raw/movie/ratings.dat` and `movies.dat` | `datasets/movie_shared_811/` |
| `export_anime_recbole_benchmark.py` | `datasets/raw/anime/data.csv` in the original D3Rec-aligned format | `datasets/anime_d3rec_811/` |
| `export_game_clean_pt_benchmark.py` | `datasets/raw/game/clean_df_C20.pt` | `datasets/game_d3rec_c20_811/` |

Each exporter accepts explicit input and output paths; inspect `--help` for the
available flags. The MovieLens exporter uses the local `preprocessing.py`
component and writes intermediate caches under `datasets/.cache/` by default.
The legacy `--d3rec-dataset-dir` option still overrides that cache location.

The Anime archive records `order_mode=d3rec`, a maximum length of 100 and an
8:1:1 split. The generic exporter's defaults differ; rebuilding with different
ordering or length options does not reproduce the same processed benchmark.

The third-party preprocessing license is preserved in `LICENSE`. See
`../THIRD_PARTY_NOTICES.md` for attribution and dataset provenance.
