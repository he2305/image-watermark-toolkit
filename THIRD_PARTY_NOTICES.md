# Third-party notices

This repository contains original glue, synchronization, ECC, and orchestration code, and depends on external watermarking models.

## VideoSeal / PixelSeal

- Upstream: https://github.com/facebookresearch/videoseal
- Copyright: Meta Platforms, Inc. and affiliates
- License: MIT
- Used for the 256-bit learned payload watermark embedder/detector.
- The PixelSeal checkpoint is downloaded by the upstream `videoseal` package and is **not redistributed by this repository**.

## WMAR / SyncSeal

- Upstream: https://github.com/facebookresearch/wmar
- SyncSeal code: https://github.com/facebookresearch/wmar/tree/main/syncseal
- Copyright: Facebook, Inc. and affiliates
- License: MIT
- An optional auxiliary TorchScript checkpoint can be downloaded from Meta's public files host using `python scripts/download_models.py`.
- The checkpoint is **not redistributed by this repository**.

This project is independent and is not affiliated with or endorsed by Meta.
