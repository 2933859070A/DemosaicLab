# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0

def register_all_modules():
    from lada.models.basicvsrpp.mmagic import register_all_modules
    register_all_modules()
    from lada.models.basicvsrpp.basicvsrpp_gan import BasicVSRPlusPlusGanNet, BasicVSRPlusPlusGan
    # The dataset module is only needed for Lada's own Dataset creation path and
    # pulls in scipy/ffmpeg transforms.  DemosaicLab uses its own dataset, so make
    # this import optional.
    try:
        from lada.models.basicvsrpp.mosaic_video_dataset import MosaicVideoDataset  # noqa: F401
    except Exception:
        pass