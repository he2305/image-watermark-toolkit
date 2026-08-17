"""Payload framing, Reed-Solomon ECC, and PixelSeal logit aggregation."""
from __future__ import annotations

from typing import Iterable

from reedsolo import ReedSolomonError, RSCodec

MAX_TEXT_BYTES = 19
ECC_BYTES = 13
TOTAL_BYTES = 32
TOTAL_BITS = TOTAL_BYTES * 8

_CODEC = RSCodec(ECC_BYTES)


def encode_codeword(text: str) -> bytes:
    data = text.encode("ascii")
    if len(data) > MAX_TEXT_BYTES:
        raise ValueError(f"Message is {len(data)} bytes; max is {MAX_TEXT_BYTES} ASCII bytes")
    padded = data.ljust(MAX_TEXT_BYTES, b"\0")
    codeword = bytes(_CODEC.encode(padded))
    if len(codeword) != TOTAL_BYTES:
        raise RuntimeError(f"Unexpected Reed-Solomon codeword length: {len(codeword)}")
    return codeword


def decode_codeword(codeword: bytes) -> str | None:
    try:
        if len(codeword) != TOTAL_BYTES:
            return None
        decoded = _CODEC.decode(codeword)
        message = bytes(decoded[0] if isinstance(decoded, tuple) else decoded)
        message = message[:MAX_TEXT_BYTES].rstrip(b"\0")
        return message.decode("ascii")
    except (ReedSolomonError, UnicodeDecodeError, ValueError, TypeError):
        return None


def bytes_to_bit_list(data: bytes) -> list[int]:
    return [((byte >> bit) & 1) for byte in data for bit in range(7, -1, -1)]


def bits_to_bytes(bits: Iterable[int]) -> bytes:
    values = [int(x) & 1 for x in bits]
    if len(values) != TOTAL_BITS:
        raise ValueError(f"Expected {TOTAL_BITS} bits, got {len(values)}")
    out = bytearray()
    for i in range(0, len(values), 8):
        value = 0
        for bit in values[i : i + 8]:
            value = (value << 1) | bit
        out.append(value)
    return bytes(out)


def encode_text(text: str):
    import torch
    return torch.tensor(bytes_to_bit_list(encode_codeword(text)), dtype=torch.float32).unsqueeze(0)


def decode_bits(bits: Iterable[int]) -> str | None:
    try:
        return decode_codeword(bits_to_bytes(bits))
    except ValueError:
        return None


def decode_logits(logits) -> str | None:
    import torch
    logits = torch.as_tensor(logits).detach().cpu().flatten()
    if logits.numel() != TOTAL_BITS:
        return None
    return decode_bits((logits > 0).to(torch.uint8).tolist())


def detect_pixel_patch(model, patch):
    import torch
    with torch.no_grad():
        result = model.detect(patch)
    preds = result["preds"] if isinstance(result, dict) else result
    logits = preds[0, 1:]
    while logits.ndim > 1:
        logits = logits.mean(dim=-1)
    return logits.detach().cpu().flatten()


def logit_confidence(logits) -> float:
    import torch
    a = torch.as_tensor(logits).detach().float().abs().flatten()
    if a.numel() == 0:
        return 0.0
    return float(0.5 * a.mean().item() + 0.5 * a.median().item())


def _trimmed_mean(stack, fraction: float = 0.20):
    import torch
    if stack.shape[0] < 5:
        return stack.mean(dim=0)
    ordered, _ = torch.sort(stack, dim=0)
    trim = int(stack.shape[0] * fraction)
    if trim == 0 or 2 * trim >= stack.shape[0]:
        return stack.mean(dim=0)
    return ordered[trim : stack.shape[0] - trim].mean(dim=0)


def _try(logits, method: str, windows: int):
    text = decode_logits(logits)
    if text is None:
        return None
    return {"text": text, "method": method, "windows": windows}


def _candidate_aggregates(records: list[dict], label: str):
    import torch
    if not records:
        return []
    stack = torch.stack([torch.as_tensor(r["logits"]).float().flatten() for r in records])
    conf = torch.tensor([max(float(r.get("confidence", 0.0)), 1e-6) for r in records], dtype=torch.float32)
    w = conf.square()
    weighted = (stack * w[:, None]).sum(dim=0) / w.sum()
    mean = stack.mean(dim=0)
    median = stack.median(dim=0).values
    trimmed = _trimmed_mean(stack)
    hard = torch.where(stack >= 0, 1.0, -1.0)
    hard_weighted = (hard * conf[:, None]).sum(dim=0)
    n = len(records)
    return [
        (weighted, f"{label} / weighted-logit mean", n),
        (mean, f"{label} / ordinary mean", n),
        (median, f"{label} / median", n),
        (trimmed, f"{label} / trimmed mean", n),
        (hard_weighted, f"{label} / confidence-weighted hard vote", n),
    ]


def try_aggregate(records: list[dict]):
    import torch
    if len(records) < 2:
        return None

    by_conf = sorted(records, key=lambda r: float(r.get("confidence", 0.0)), reverse=True)
    sizes = [k for k in (4, 8, 12, 16, 24, 32) if len(by_conf) >= k]
    sizes.append(len(by_conf))
    sizes = list(dict.fromkeys(sizes))

    for k in sizes:
        subset = by_conf[:k]
        for logits, method, windows in _candidate_aggregates(subset, f"top {k} confidence windows"):
            out = _try(logits, method, windows)
            if out is not None:
                return out

    stack_all = torch.stack([torch.as_tensor(r["logits"]).float().flatten() for r in records])
    consensus = torch.where(stack_all.median(dim=0).values >= 0, 1.0, -1.0)
    scored = []
    for r in records:
        logits = torch.as_tensor(r["logits"]).float().flatten()
        sign = torch.where(logits >= 0, 1.0, -1.0)
        agreement = float((sign == consensus).float().mean().item())
        score = max(float(r.get("confidence", 0.0)), 1e-6) * agreement * agreement
        scored.append((score, r))
    by_consensus = [r for _, r in sorted(scored, key=lambda x: x[0], reverse=True)]

    for k in sizes:
        subset = by_consensus[:k]
        for logits, method, windows in _candidate_aggregates(subset, f"top {k} consensus windows"):
            out = _try(logits, method, windows)
            if out is not None:
                return out
    return None
