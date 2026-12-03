# DemosaicLab

DemosaicLab is a local Windows tool for mosaic restoration, annotation, paired-data training, and conservative video processing.

## Source distribution

This repository contains the editable application source, vendored Lada source, configuration, documentation, and license notices. Personal media, datasets, training experiments, private model weights, and local machine paths are intentionally excluded.

The repository is not a one-click binary installer. For a local development setup, see `requirements.txt` and `docs/ENVIRONMENT.md`. The tested Windows portable bundle is published separately when its third-party redistribution terms and GitHub asset limits allow it.

## Important boundary

Mosaic restoration is an estimate, not recovery of hidden original pixels. Compare outputs against the input and keep original media. The optional speculative completion feature is explicitly experimental and only changes supplied masks.

## License

The application layer and vendored components retain their own licenses. Read `LICENSE.md`, `THIRD_PARTY.md`, and `vendor/lada/LICENSE.md` before redistributing modified builds.
