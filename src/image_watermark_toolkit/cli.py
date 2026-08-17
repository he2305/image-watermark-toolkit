from __future__ import annotations

import argparse
from pathlib import Path

from .core import DEFAULT_SYNC_STRENGTH
from .decoder import SUPPORTED as DECODE_SUPPORTED, decode_image, load_pixel_model as load_decoder_model
from .encoder import DEFAULT_PAYLOAD_STRENGTH, SUPPORTED as ENCODE_SUPPORTED, encode_image, load_aux_sync_model, load_pixel_model as load_encoder_model


def _resolve_input(value: str, fallback_dir: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    fallback = Path(fallback_dir) / value
    if fallback.exists():
        return fallback
    return path


def encode_main(argv=None):
    p = argparse.ArgumentParser(description="Encode an invisible image watermark")
    p.add_argument("input", nargs="?", help="Input image path")
    p.add_argument("message_pos", nargs="?", help="ASCII payload, maximum 19 bytes")
    p.add_argument("-m", "--message", help="ASCII payload, maximum 19 bytes")
    p.add_argument("-o", "--output")
    p.add_argument("--all", action="store_true", help="Encode every supported image in --input-dir")
    p.add_argument("--input-dir", default="encode_in")
    p.add_argument("--output-dir", default="encode_out")
    p.add_argument("--strength", type=float, default=DEFAULT_PAYLOAD_STRENGTH)
    p.add_argument("--sync-strength", type=float, default=DEFAULT_SYNC_STRENGTH)
    p.add_argument("--aux-sync", default="models/syncmodel.jit.pt", help="Auxiliary sync checkpoint path; use 'none' to disable")
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--write-sidecar", action="store_true", help="Write settings sidecar (payload text is never written)")
    args = p.parse_args(argv)

    message = args.message or args.message_pos
    # Backward-compatible batch shorthand: watermark-encode --all "message"
    if args.all and message is None and args.input is not None:
        message = args.input
        args.input = None
    if message is None:
        p.error("a payload message is required")

    model = load_encoder_model(args.strength)
    aux_path = None if str(args.aux_sync).lower() in {"none", "off", "false", "0"} else Path(args.aux_sync)
    aux = load_aux_sync_model(aux_path) if aux_path else None

    if args.all:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(x for x in input_dir.iterdir() if x.is_file() and x.suffix.lower() in ENCODE_SUPPORTED)
        if not files:
            raise SystemExit(f"No supported images in {input_dir}")
        for path in files:
            encode_image(path, message, output_dir=output_dir, pixel_model=model, sync_strength=args.sync_strength, aux_sync_model=aux, jpeg_quality=args.jpeg_quality, write_sidecar=args.write_sidecar)
    else:
        if not args.input:
            p.error("input is required unless --all is used")
        encode_image(_resolve_input(args.input, args.input_dir), message, output_path=Path(args.output) if args.output else None, pixel_model=model, sync_strength=args.sync_strength, aux_sync_model=aux, jpeg_quality=args.jpeg_quality, write_sidecar=args.write_sidecar)


def decode_main(argv=None):
    p = argparse.ArgumentParser(description="Decode an invisible image watermark")
    p.add_argument("input", nargs="?", help="Input image path")
    p.add_argument("--all", action="store_true", help="Decode every supported image in --input-dir")
    p.add_argument("--input-dir", default="decode_in")
    p.add_argument("--output-dir", default="decode_out")
    p.add_argument("--save-rectified", action="store_true")
    p.add_argument("--scale-min", type=float, default=0.25)
    p.add_argument("--scale-max", type=float, default=2.5)
    p.add_argument("--pixel-budget", type=int, default=96)
    args = p.parse_args(argv)

    model = load_decoder_model()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.all:
        input_dir = Path(args.input_dir)
        files = sorted(x for x in input_dir.iterdir() if x.is_file() and x.suffix.lower() in DECODE_SUPPORTED)
        if not files:
            raise SystemExit(f"No supported images in {input_dir}")
    else:
        if not args.input:
            p.error("input is required unless --all is used")
        files = [_resolve_input(args.input, args.input_dir)]

    any_ok = False
    for path in files:
        result_path = output_dir / f"{path.stem}.txt"
        debug_path = output_dir / f"{path.stem}_rectified.jpg" if args.save_rectified else None
        result = decode_image(path, pixel_model=model, result_path=result_path, debug_rectified_path=debug_path, scale_min=args.scale_min, scale_max=args.scale_max, pixel_budget=args.pixel_budget)
        if result is None:
            print(f"FAILED: {path}")
        else:
            any_ok = True
            print(f"OK: {path} -> {result['text']}")
    if not any_ok:
        raise SystemExit(2)
