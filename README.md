# Image Watermark Toolkit

Experimental invisible image watermarking for carrying a short ownership/provenance string through common image edits such as cropping, rotation, resizing, and JPEG recompression.

The toolkit combines a repeated 256-bit learned watermark payload, Reed-Solomon error correction, and a blind synchronization layer. Decoding does **not** require the original image dimensions, EXIF metadata, filename, or a sidecar database.

> **Status:** research / experimental. Robustness is not guaranteed for every image or transformation. This is not a cryptographic signature or proof-of-ownership system.

## Features

- Up to **19 ASCII bytes** of user payload.
- 256-bit payload protected by **13 Reed-Solomon parity bytes**.
- Repeated independent payload copies across large images.
- Blind recovery after crop/rotation/resize in supported cases.
- Multi-copy logit voting before ECC validation.
- JPEG and PNG support.
- ICC profile preservation on output.
- Single-image and batch CLIs.
- No plaintext payload sidecar unless you create one yourself.

## Dependencies

This project uses Meta's open-source **PixelSeal** model through the VideoSeal repository. An auxiliary SyncSeal checkpoint can also be embedded during encoding. Both upstream repositories are MIT-licensed; their model files are not redistributed here. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Installation

### 1. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install this repository

```bash
python -m pip install -e '.[dev]'
```

### 3. Install VideoSeal / PixelSeal

The upstream VideoSeal project has a larger training-oriented dependency set. The helper below installs from the official GitHub repository while avoiding a known packaging pain point on some macOS environments:

```bash
./scripts/install_videoseal.sh
```

Alternatively, follow VideoSeal's official installation instructions directly.

### 4. Download the optional auxiliary synchronization checkpoint

The encoder enables the auxiliary checkpoint by default. Download it from Meta's official public files host:

```bash
python scripts/download_models.py
```

To encode without it, pass:

```bash
--aux-sync none
```

## Quick start

### Encode one image

```bash
watermark-encode photo.jpg "owner-camera-date"
```

By default this creates:

```text
photo_wm.jpg
```

Use an explicit output path if preferred:

```bash
watermark-encode photo.jpg "owner-camera-date" -o output/photo_wm.jpg
```

The payload must be ASCII and at most 19 bytes.

### Decode one image

```bash
watermark-decode attacked_photo.jpg
```

The result is also written to `decode_out/attacked_photo.txt`.

### Batch encode

Put supported images in `encode_in/`:

```bash
watermark-encode --all --message "owner-camera-date"
```

Outputs go to `encode_out/`.

### Batch decode

Put images in `decode_in/`:

```bash
watermark-decode --all
```

Results go to `decode_out/`.

## Default parameters

| Setting | Default |
|---|---:|
| Payload capacity | 19 ASCII bytes |
| RS parity | 13 bytes |
| Learned payload size | 256 bits |
| Payload cell | 1024×1024 px |
| Payload strength | 0.4 |
| Sync strength | 0.8 / 255 max before adaptive masking |
| JPEG output quality | 95, 4:4:4 |
| Geometry validation budget | 96 payload probes |

These defaults were selected experimentally and are not universal optima.

## Python API

```python
from pathlib import Path
from image_watermark_toolkit import encode_image, decode_image

encode_image(Path("photo.jpg"), "owner-camera-date")
result = decode_image(Path("photo_wm.jpg"))
print(result)
```

For repeated work, load the PixelSeal model once and pass it into `encode_image` / `decode_image` rather than reloading per file.

## What is and is not claimed

This repository is intended for experimentation with robust invisible metadata/ownership marks. Manual development tests included combinations of crop, rotation, resize, local edits, and JPEG recompression, but this release does not claim a formal benchmark or universal attack resistance.

In particular, successful recovery is not guaranteed after extremely small crops, severe nonlinear/projective deformation, aggressive image regeneration, adversarial watermark removal, or transformations that destroy most of the embedded signal.

An unwatermarked natural image may generate synchronization hypotheses. Those hypotheses are **not** treated as detections: the learned payload must decode and pass Reed-Solomon validation before the toolkit reports success.

## Model files and repository hygiene

Do not commit checkpoints or personal test photographs. `.gitignore` excludes the default model and workflow directories.

This repository does not redistribute PixelSeal or SyncSeal weights. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT. See [LICENSE](LICENSE).

## Contributing and testing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/TESTING.md](docs/TESTING.md). Geometry/robustness changes should be tested against both a known-positive watermarked image and an unwatermarked negative control.

For first-time GitHub publication, see [PUBLISHING.md](PUBLISHING.md).

## Development history

A concise record of the major successful and rejected approaches is available in [docs/DEVELOPMENT_HISTORY.md](docs/DEVELOPMENT_HISTORY.md).
