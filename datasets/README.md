# Extracted benchmark location

The tracked subdirectories contain dataset statistics. Extract the archives in
`data/` from the repository root to populate these directories with interaction
and item files; see [`data/README.md`](../data/README.md).

The model and evaluator resolve this directory relative to the repository root.
Keep dataset names unchanged, as they are also used in filenames and checkpoint
configuration checks. Extracted interactions and item files are ignored by Git.

`raw/` and `.cache/` are optional local input/cache directories used by the
preprocessing tools; they are not distributed or tracked.
