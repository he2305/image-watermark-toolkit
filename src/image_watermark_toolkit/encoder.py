"""High-level image watermark encoder."""
from __future__ import annotations

import gc
from pathlib import Path

import torch
import videoseal
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor

from .core import DEFAULT_SYNC_STRENGTH, PAYLOAD_TILE, add_sync_layer
from .payload import encode_text

DEFAULT_PAYLOAD_STRENGTH = 0.4
SUPPORTED = {".jpg", ".jpeg", ".png"}


def load_pixel_model(strength: float = DEFAULT_PAYLOAD_STRENGTH):
    model = videoseal.load("pixelseal")
    model.eval()
    model.blender.scaling_w = strength
    return model


def load_aux_sync_model(path: Path | None):
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"Auxiliary synchronization checkpoint not found: {path}")
    model = torch.jit.load(str(path), map_location="cpu")
    model.eval()
    return model


def default_output_path(input_path: Path, output_dir: Path | None = None) -> Path:
    directory = output_dir if output_dir is not None else input_path.parent
    return directory / f"{input_path.stem}_wm{input_path.suffix.lower()}"


def encode_image(
    input_path: Path,
    message: str,
    *,
    output_path: Path | None = None,
    output_dir: Path | None = None,
    pixel_model=None,
    payload_strength: float = DEFAULT_PAYLOAD_STRENGTH,
    sync_strength: float = DEFAULT_SYNC_STRENGTH,
    tile_size: int = PAYLOAD_TILE,
    aux_sync_model=None,
    jpeg_quality: int = 95,
    write_sidecar: bool = False,
) -> Path:
    input_path = Path(input_path)
    if input_path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported image type: {input_path.suffix}")
    output_path = Path(output_path) if output_path else default_output_path(input_path, output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    owns_model = pixel_model is None
    if pixel_model is None:
        pixel_model = load_pixel_model(payload_strength)
    msg = encode_text(message)

    source = Image.open(input_path)
    icc_profile = source.info.get("icc_profile")
    image = source.convert("RGB")
    img = ToTensor()(image).unsqueeze(0)
    _, _, h, w = img.shape
    cols, rows = w // tile_size, h // tile_size
    copies = cols * rows
    if copies == 0:
        raise ValueError(f"Image must contain at least one {tile_size}x{tile_size} payload tile")

    print(f"Encoding: {input_path}")
    print(f"Image size: {w} x {h}; payload copies: {copies}")

    tiled = img.clone()
    done = 0
    for row in range(rows):
        y0, y1 = row * tile_size, (row + 1) * tile_size
        for col in range(cols):
            x0, x1 = col * tile_size, (col + 1) * tile_size
            patch = img[:, :, y0:y1, x0:x1]
            with torch.no_grad():
                result = pixel_model.embed(patch, msgs=msg)
            tiled[:, :, y0:y1, x0:x1] = result["imgs_w"]
            done += 1
            print(f"\rPayload copies: {done}/{copies}", end="", flush=True)
            del patch, result
    print()

    current = tiled
    if aux_sync_model is not None:
        with torch.no_grad():
            sync_result = aux_sync_model.embed(current)
        current = sync_result["imgs_w"].cpu()

    final_img = add_sync_layer(current, strength_levels=sync_strength)
    pil_output = ToPILImage()(final_img[0])
    suffix = output_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        kwargs = {"format": "JPEG", "quality": int(jpeg_quality), "subsampling": 0, "optimize": True}
        if icc_profile:
            kwargs["icc_profile"] = icc_profile
        pil_output.save(output_path, **kwargs)
    elif suffix == ".png":
        kwargs = {"format": "PNG"}
        if icc_profile:
            kwargs["icc_profile"] = icc_profile
        pil_output.save(output_path, **kwargs)
    else:
        raise ValueError("Output must be .jpg/.jpeg or .png")

    if write_sidecar:
        # Deliberately excludes the embedded message.
        sidecar = output_path.with_suffix(output_path.suffix + ".txt")
        sidecar.write_text(
            f"tile_size={tile_size}\n"
            f"copies={copies}\n"
            f"payload_strength={pixel_model.blender.scaling_w}\n"
            f"sync_strength={sync_strength}\n"
            f"aux_sync={'yes' if aux_sync_model is not None else 'no'}\n"
        )

    print(f"Saved: {output_path}")
    if owns_model:
        del pixel_model
    del source, image, img, tiled, current, final_img, pil_output
    gc.collect()
    return output_path
