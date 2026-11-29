# Snapshot status

- Repository: https://github.com/18344556815/yudingyu
- Layout updated on 2026-11-29: `tools/`, `preprocessing/`, and `datasets/`
  replace the former `D3Rec/` directory. Model modules remain in `recstest/SMLDR/`.
- Required helper modules and entry points were restored from the original
  publication commit before relocation.
- Model equations, losses, item IDs, split records, and evaluation protocol are unchanged.
- Inference now retains personalized `w_u` by default in validation selection,
  test sweeps, and the runnable example. An explicit disabling switch remains for ablation.
- Data ZIP member paths and archive checksums changed; the 12 item/interaction
  file checksums did not change.
- Verification: all Python sources parse, all 8 validation-selection/CLI
  regression tests pass, and all three archives extract into the new dataset
  directories and pass the existing data checksum verifier.
- Repository-relative model, runner, and preprocessing paths were checked;
  the core model and reranking computations match the original publication.
- No pretrained checkpoints are included. Linux final-run parity and an exact
  environment lock remain unverified; GPU experiments have not been rerun.
- `requirements.txt` lists direct dependencies, not a verified environment lock.
- The original SMLDR code has no selected license; `preprocessing/LICENSE`
  applies to the corresponding third-party preprocessing component.
- Dataset provenance and terms are described in `THIRD_PARTY_NOTICES.md`.
