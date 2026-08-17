"""Image Watermark Toolkit public API."""

__version__ = "0.1.0"


def encode_image(*args, **kwargs):
    from .encoder import encode_image as _encode_image
    return _encode_image(*args, **kwargs)


def decode_image(*args, **kwargs):
    from .decoder import decode_image as _decode_image
    return _decode_image(*args, **kwargs)


def max_text_bytes() -> int:
    from .payload import MAX_TEXT_BYTES
    return MAX_TEXT_BYTES


__all__ = ["encode_image", "decode_image", "max_text_bytes"]
