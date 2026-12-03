# Third-party components

DemosaicLab is a training/inference layer around the following projects.

## Lada (AGPL-3.0)
- Source: https://codeberg.org/ladaapp/lada (v0.11.0)
- Vendored at: `vendor/lada/`
- Used for: BasicVSR++ network, mmagic training framework, mosaic degradation
  utilities, YOLO mosaic detector wrapper, video pipeline.
- License: AGPL-3.0, see `vendor/lada/LICENSE.md`.

## BasicVSR++ / MMagic (Apache-2.0)
- Vendored inside Lada at `vendor/lada/lada/models/basicvsrpp/mmagic/`.
- License notices are kept in the source headers.

## PyTorch (BSD-3-Clause)
- Runtime reused from the installed Lada bundle; not redistributed here.

## FFmpeg
- Used as an external executable for clip extraction and video encoding.
- License depends on the build (the bundled Lada/gvsbuild build is LGPL/GPL).

## Ultralytics YOLO (AGPL-3.0)
- Used only for mosaic region detection (via Lada's bundled runtime).

## Pre-trained weights
- `models/pretrained/lada_mosaic_restoration_model_generic_v1.2.pth`
- `models/pretrained/lada_mosaic_detection_model_v4_fast.pt`
- `models/pretrained/spynet_20210409-c6c1bd09.pth` (BasicVSR++ SPyNet, Apache-2.0)
These weights keep their original licenses (Lada weights are AGPL-3.0).
