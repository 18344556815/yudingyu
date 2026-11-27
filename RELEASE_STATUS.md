# Snapshot status

- Destination: https://github.com/18344556815/yudingyu
- Source: the previously prepared SMLDR package dated 2026-11-24.
- Model, losses, checkpoint loading, and evaluation code: unchanged from that package.
- Data: three processed benchmark ZIP archives included in `data/`.
- Data verification: all 12 item/interaction files and all three archives match
  their recorded SHA-256 checksums; archive statistics match the manifest.
- Python syntax: all 13 Python source files parsed successfully.
- Validation-selection regression checks: all 7 tests passed in the isolated
  bundled Python runtime on 2026-11-27; GPU experiments have not been rerun.
- No model checkpoints, private credentials, or local experiment output are included.
- Linux final-run code parity and an exact training environment lock remain unverified.
- `requirements.txt` lists direct dependencies, not a verified environment lock.
- The original SMLDR code has no selected license; `D3Rec/LICENSE` applies only
  to the corresponding third-party component.
- Dataset terms and unresolved provenance details are described in
  `THIRD_PARTY_NOTICES.md`; inclusion does not grant additional dataset rights.
