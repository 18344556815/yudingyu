# Processed benchmarks

These archives preserve the existing training, validation, and test splits used
by the bundled SMLDR scripts. Extract them from the repository root:

```bash
python -m zipfile -e data/movie_shared_811.zip .
python -m zipfile -e data/anime_d3rec_811.zip .
python -m zipfile -e data/game_d3rec_c20_811.zip .
python scripts/verify_data.py
```

Files are extracted into `D3Rec/comparison_data/<dataset>/`. Each archive contains
the item-category file, three interaction split files, and dataset statistics.
The existing `data_manifest.json` records original file and archive checksums.
Do not generate new random splits for comparison with the reported experiments.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for dataset sources and terms.
