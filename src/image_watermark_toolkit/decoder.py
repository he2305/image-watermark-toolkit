"""High-level image watermark decoder."""
from __future__ import annotations

import gc
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import videoseal
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor

from .core import (
    PAYLOAD_TILE,
    SYNC_CELL,
    extract_patch,
    find_geometry_candidates,
    image_gray,
    rectification_geometry,
    score_geometry_phase,
)
from .payload import decode_logits, detect_pixel_patch, logit_confidence, try_aggregate

SUPPORTED = {".jpg", ".jpeg", ".png"}
DEFAULT_RAW_EXACT = 16
DEFAULT_SYNC_CANDIDATES = 160
DEFAULT_PHASE_REFINE = 48
DEFAULT_GEOMETRY_CANDIDATES = 10
DEFAULT_PIXEL_BUDGET = 96


def load_pixel_model():
    model = videoseal.load("pixelseal")
    model.eval()
    return model


def exact_locations(w, h, tile=PAYLOAD_TILE, limit=16):
    locations = []
    for y in range(0, h - tile + 1, tile):
        for x in range(0, w - tile + 1, tile):
            d = (x + tile / 2 - w / 2) ** 2 + (y + tile / 2 - h / 2) ** 2
            locations.append((d, x, y))
    locations.sort(key=lambda q: q[0])
    return [(x, y) for _, x, y in locations[:limit]]


def raw_fast_decode(pixel_model, img, limit=DEFAULT_RAW_EXACT):
    _, _, h, w = img.shape
    records = []
    for x, y in exact_locations(w, h, limit=limit):
        patch = img[:, :, y : y + PAYLOAD_TILE, x : x + PAYLOAD_TILE]
        if patch.shape[-2:] != (PAYLOAD_TILE, PAYLOAD_TILE):
            continue
        logits = detect_pixel_patch(pixel_model, patch)
        text = decode_logits(logits)
        conf = logit_confidence(logits)
        if text is not None:
            return {"text": text, "method": f"raw exact direct ({x},{y})", "windows": 1}
        records.append({"logits": logits, "confidence": conf, "x": x, "y": y})
        if len(records) in {4, 8, 12, 16}:
            aggregate = try_aggregate(records)
            if aggregate is not None:
                return {"text": aggregate["text"], "method": f"raw exact / {aggregate['method']}", "windows": aggregate["windows"]}
    return None


def _phase_values(phase_sync):
    return [int((phase_sync + k * SYNC_CELL) % PAYLOAD_TILE) for k in range(PAYLOAD_TILE // SYNC_CELL)]


def _origin_values(length, phase, window=768):
    inner = (PAYLOAD_TILE - window) // 2
    n_min = math.ceil((-phase - inner) / PAYLOAD_TILE)
    n_max = math.floor((length - window - phase - inner) / PAYLOAD_TILE)
    if n_max < n_min:
        return []
    return [int(phase + n * PAYLOAD_TILE + inner) for n in range(n_min, n_max + 1)]


def _locations_for_phase(w, h, px, py, window=768):
    xs = _origin_values(w, px, window)
    ys = _origin_values(h, py, window)
    out = []
    for y in ys:
        for x in xs:
            d = (x + window / 2 - w / 2) ** 2 + (y + window / 2 - h / 2) ** 2
            out.append((d, x, y))
    out.sort(key=lambda q: q[0])
    return [(x, y) for _, x, y in out]


def validate_geometry(pixel_model, img, item, budget=DEFAULT_PIXEL_BUDGET, window=768):
    phase = item["phase"]
    geometry = item.get("cand", item)
    A = geometry["A"]
    _, _, h, w = img.shape
    try:
        M, target_w, target_h = rectification_geometry(A, w, h)
    except np.linalg.LinAlgError:
        return None, {"used": 0, "skipped": 0}
    if target_w > 16000 or target_h > 16000:
        return None, {"used": 0, "skipped": 0}

    buckets = []
    for py in _phase_values(phase["phase_y"]):
        for px in _phase_values(phase["phase_x"]):
            locs = _locations_for_phase(target_w, target_h, px, py, window)
            if locs:
                buckets.append({"px": px, "py": py, "locs": locs, "records": []})

    source_rgb = img[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    source_valid = np.ones((h, w), dtype=np.float32)
    used = skipped = depth = 0
    while used < budget:
        added = False
        for bucket in buckets:
            if depth >= len(bucket["locs"]):
                continue
            x, y = bucket["locs"][depth]
            added = True
            patch_np = extract_patch(source_rgb, M, x, y, window)
            valid = extract_patch(source_valid, M, x, y, window, nearest=True)
            if float(np.mean(valid > 0.5)) < 0.78:
                skipped += 1
                continue
            patch = torch.from_numpy(patch_np).permute(2, 0, 1).unsqueeze(0)
            if float(patch.std().item()) < 0.015:
                skipped += 1
                continue
            logits = detect_pixel_patch(pixel_model, patch)
            used += 1
            text = decode_logits(logits)
            conf = logit_confidence(logits)
            if text is not None:
                return {
                    "text": text,
                    "method": f"geometry direct phase=({bucket['px']},{bucket['py']})",
                    "windows": 1,
                    "phase_x": bucket["px"],
                    "phase_y": bucket["py"],
                }, {"used": used, "skipped": skipped, "target_w": target_w, "target_h": target_h}
            bucket["records"].append({"logits": logits, "confidence": conf, "x": x, "y": y})
            if len(bucket["records"]) in {2, 4, 6, 8}:
                aggregate = try_aggregate(bucket["records"])
                if aggregate is not None:
                    return {
                        "text": aggregate["text"],
                        "method": f"sync phase=({bucket['px']},{bucket['py']}) / {aggregate['method']}",
                        "windows": aggregate["windows"],
                        "phase_x": bucket["px"],
                        "phase_y": bucket["py"],
                    }, {"used": used, "skipped": skipped, "target_w": target_w, "target_h": target_h}
            if used >= budget:
                break
        if not added:
            break
        depth += 1
    return None, {"used": used, "skipped": skipped, "target_w": target_w, "target_h": target_h}


def identity_candidate():
    return {"proposal": 0.0, "scale": 1.0, "angle_deg": 0.0, "A": np.eye(2, dtype=np.float64), "identity": True}


def save_rectified_debug(img, candidate, output_path):
    _, _, h, w = img.shape
    M, tw, th = rectification_geometry(candidate["A"], w, h)
    if tw > 16000 or th > 16000:
        return None
    arr = img[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    rect = cv2.warpAffine(arr, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    out = torch.from_numpy(rect).permute(2, 0, 1)
    ToPILImage()(out.clamp(0, 1)).save(output_path, format="JPEG", quality=95, subsampling=0)
    return output_path


def decode_image(
    input_path: Path,
    *,
    pixel_model=None,
    result_path: Path | None = None,
    debug_rectified_path: Path | None = None,
    scale_min: float = 0.25,
    scale_max: float = 2.5,
    analysis_max: int = 3072,
    peak_limit: int = 500,
    sync_candidates: int = DEFAULT_SYNC_CANDIDATES,
    phase_refine: int = DEFAULT_PHASE_REFINE,
    phase_patch: int = 768,
    geometry_candidates: int = DEFAULT_GEOMETRY_CANDIDATES,
    pixel_budget: int = DEFAULT_PIXEL_BUDGET,
    raw_exact: int = DEFAULT_RAW_EXACT,
):
    input_path = Path(input_path)
    owns_model = pixel_model is None
    if pixel_model is None:
        pixel_model = load_pixel_model()

    image = Image.open(input_path).convert("RGB")
    img = ToTensor()(image).unsqueeze(0)
    _, _, h, w = img.shape
    print(f"Decoding: {input_path}; size {w} x {h}")

    raw = raw_fast_decode(pixel_model, img, raw_exact)
    if raw is not None:
        result = {**raw, "mode": "raw fast path"}
        if result_path:
            Path(result_path).write_text(f"ECC: OK\nRecovered text: {result['text']}\nRecovery mode: {result['mode']}\nRecovery method: {result['method']}\n")
        return result

    gray = image_gray(img)
    proposals = find_geometry_candidates(img, min_scale=scale_min, max_scale=scale_max, analysis_max=analysis_max, peak_limit=peak_limit, output_candidates=sync_candidates)
    proposals.insert(0, identity_candidate())

    quick = []
    for rank, cand in enumerate(proposals, start=1):
        ph = score_geometry_phase(gray, cand["A"], patch_size=phase_patch, max_patches=1)
        if ph is not None:
            quick.append({"rank": rank, "cand": cand, "phase": ph, "quick_score": ph["score"]})
    quick.sort(key=lambda r: r["quick_score"], reverse=True)
    quick = quick[:phase_refine]

    refined = []
    for item in quick:
        ph = score_geometry_phase(gray, item["cand"]["A"], patch_size=phase_patch, max_patches=5)
        if ph is not None:
            refined.append({"rank": item["rank"], "cand": item["cand"], "phase": ph})
    refined.sort(key=lambda r: (r["phase"]["support"], r["phase"]["score"]), reverse=True)

    for order, item in enumerate(refined[:geometry_candidates], start=1):
        result, diag = validate_geometry(pixel_model, img, item, budget=pixel_budget)
        if result is None:
            continue
        c, p = item["cand"], item["phase"]
        result.update({"mode": "geometry recovery", "rotation_deg": c["angle_deg"], "scale": c["scale"], "sync_phase_x": p["phase_x"], "sync_phase_y": p["phase_y"]})
        if debug_rectified_path:
            save_rectified_debug(img, c, Path(debug_rectified_path))
        if result_path:
            Path(result_path).write_text(
                "ECC: OK\n"
                f"Recovered text: {result['text']}\n"
                f"Rotation degrees: {result['rotation_deg']:.8f}\n"
                f"Scale: {result['scale']:.8f}\n"
                f"Recovery method: {result['method']}\n"
            )
        return result

    if result_path:
        Path(result_path).write_text("ECC: FAILED\n")
    if owns_model:
        del pixel_model
    del image, img
    gc.collect()
    return None
