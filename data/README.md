# Processed benchmark archives

Run these commands from the repository root:

```bash
python -m zipfile -e data/movie_shared_811.zip .
python -m zipfile -e data/anime_d3rec_811.zip .
python -m zipfile -e data/game_d3rec_c20_811.zip .
python scripts/verify_data.py
```

Each archive extracts into `datasets/<dataset>/` and contains `.train.inter`,
`.valid.inter`, `.test.inter`, `.item`, and `.stats.json` files. The train,
validation, and test records are identical to the previous publication package.
Only their directory paths changed. Do not create a new split for reproduction.
File sizes and SHA-256 checksums are recorded in `data_manifest.json`.

The archives contain processed data. Optional preprocessing tools and their
input requirements are documented in [`preprocessing/README.md`](../preprocessing/README.md).
See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for sources and terms.
