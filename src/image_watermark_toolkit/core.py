import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

PAYLOAD_TILE = 1024
SYNC_CELL = 256
SYNC_SEED = 0x5EED1234
DEFAULT_SYNC_STRENGTH = 0.8


def _smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def visibility_mask(
    img,
    analysis_max=1024,
    shadow_low=0.10,
    shadow_high=0.60,
    brightness_min_weight=0.45,
    texture_low=0.008,
    texture_high=0.040,
    texture_min_weight=0.55,
):
    _, _, H, W = img.shape
    gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    small = gray
    if max(H, W) > analysis_max:
        d = analysis_max / float(max(H, W))
        small = F.interpolate(
            gray,
            size=(max(128, int(round(H * d))), max(128, int(round(W * d)))),
            mode="area",
        )

    b = _smoothstep((small - shadow_low) / (shadow_high - shadow_low))
    bw = brightness_min_weight + (1.0 - brightness_min_weight) * b

    dx = F.pad(small[:, :, :, 1:] - small[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(small[:, :, 1:, :] - small[:, :, :-1, :], (0, 0, 0, 1))
    grad = torch.sqrt(dx * dx + dy * dy + 1e-12)
    texture = F.avg_pool2d(grad, kernel_size=17, stride=1, padding=8)
    t = _smoothstep((texture - texture_low) / (texture_high - texture_low))
    tw = texture_min_weight + (1.0 - texture_min_weight) * t

    mask = F.avg_pool2d(bw * tw, kernel_size=9, stride=1, padding=4)
    return F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1)


def pn_tile():
    rng = np.random.default_rng(SYNC_SEED)
    tile = rng.choice([-1.0, 1.0], size=(SYNC_CELL, SYNC_CELL)).astype(np.float32)
    # Mild blur moves energy away from single-pixel noise so it survives
    # resampling/JPEG while retaining a sharp autocorrelation peak.
    tile = cv2.GaussianBlur(tile, (0, 0), sigmaX=0.7, sigmaY=0.7)
    tile -= float(tile.mean())
    tile /= float(np.max(np.abs(tile)) + 1e-9)
    return tile.astype(np.float32)


_PN_TILE = pn_tile()
_PN_REFERENCE = _PN_TILE - cv2.GaussianBlur(_PN_TILE, (0, 0), sigmaX=1.2, sigmaY=1.2)
_PN_REFERENCE -= float(_PN_REFERENCE.mean())
_PN_REFERENCE_FFT = np.fft.fft2(_PN_REFERENCE)


def add_sync_layer(img, strength_levels=DEFAULT_SYNC_STRENGTH, chunk_rows=256):
    if img.ndim != 4 or img.shape[0] != 1 or img.shape[1] != 3:
        raise ValueError("Expected [1,3,H,W]")

    _, _, H, W = img.shape
    mask = visibility_mask(img)
    out = img.clone()
    amp = float(strength_levels) / 255.0
    tile_t = torch.from_numpy(_PN_TILE).to(device=img.device, dtype=img.dtype)

    for y0 in range(0, H, chunk_rows):
        y1 = min(H, y0 + chunk_rows)
        rows = torch.arange(y0, y1, device=img.device) % SYNC_CELL
        cols = torch.arange(W, device=img.device) % SYNC_CELL
        pattern = tile_t[rows[:, None], cols[None, :]]
        out[:, :, y0:y1, :] = (
            out[:, :, y0:y1, :]
            + amp * pattern[None, None, :, :] * mask[:, :, y0:y1, :]
        ).clamp(0.0, 1.0)

    return out


def image_gray(img):
    g = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    return g[0, 0].detach().cpu().numpy().astype(np.float32)


def rectification_geometry(A, source_w, source_h):
    Ainv = np.linalg.inv(A)
    corners = np.asarray(
        [[0.0, 0.0], [source_w - 1.0, 0.0], [source_w - 1.0, source_h - 1.0], [0.0, source_h - 1.0]],
        dtype=np.float64,
    )
    q = (Ainv @ corners.T).T
    mins = np.floor(np.min(q, axis=0))
    maxs = np.ceil(np.max(q, axis=0))
    target_w = int(maxs[0] - mins[0] + 1)
    target_h = int(maxs[1] - mins[1] + 1)
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = Ainv
    M[:, 2] = -mins
    return M, target_w, target_h


def extract_patch(source, M, x, y, size, nearest=False):
    PM = M.copy().astype(np.float64)
    PM[0, 2] -= float(x)
    PM[1, 2] -= float(y)
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    border = 0.0 if source.ndim == 2 else (0.0, 0.0, 0.0)
    return cv2.warpAffine(source, PM, (size, size), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _fold_period(residual, valid):
    P = SYNC_CELL
    H, W = residual.shape
    accum = np.zeros((P, P), dtype=np.float64)
    weight = np.zeros((P, P), dtype=np.float64)
    for y0 in range(0, H, P):
        y1 = min(H, y0 + P)
        bh = y1 - y0
        for x0 in range(0, W, P):
            x1 = min(W, x0 + P)
            bw = x1 - x0
            v = valid[y0:y1, x0:x1]
            accum[:bh, :bw] += residual[y0:y1, x0:x1] * v
            weight[:bh, :bw] += v
    folded = np.zeros((P, P), dtype=np.float32)
    good = weight > 0.5
    folded[good] = (accum[good] / weight[good]).astype(np.float32)
    return folded


def phase_from_patch(patch, valid):
    valid = (valid > 0.5).astype(np.float32)
    num = cv2.GaussianBlur(patch * valid, (0, 0), sigmaX=1.2, sigmaY=1.2)
    den = cv2.GaussianBlur(valid, (0, 0), sigmaX=1.2, sigmaY=1.2)
    residual = (patch - num / np.maximum(den, 1e-3)) * valid
    folded = _fold_period(residual, valid)
    folded -= float(folded.mean())
    corr = np.fft.ifft2(np.fft.fft2(folded) * np.conj(_PN_REFERENCE_FFT)).real
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[iy, ix])
    median = float(np.median(corr))
    std = float(np.std(corr) + 1e-9)
    z = (peak - median) / std
    return {"z": float(z), "phase_x": int(ix), "phase_y": int(iy)}


def _circular_distance(a, b, period=SYNC_CELL):
    d = abs(int(a) - int(b)) % period
    return min(d, period - d)


def score_geometry_phase(gray, A, patch_size=768, max_patches=5, max_dim=16000):
    H, W = gray.shape
    try:
        M, target_w, target_h = rectification_geometry(A, W, H)
    except np.linalg.LinAlgError:
        return None
    if target_w > max_dim or target_h > max_dim or target_w < patch_size or target_h < patch_size:
        return None

    centers = [
        (0.50, 0.50), (0.30, 0.50), (0.70, 0.50),
        (0.50, 0.30), (0.50, 0.70), (0.30, 0.30),
        (0.70, 0.70), (0.30, 0.70), (0.70, 0.30),
    ]
    records = []
    source_valid = np.ones((H, W), dtype=np.float32)

    for fx, fy in centers:
        x = int(round(fx * target_w - patch_size / 2))
        y = int(round(fy * target_h - patch_size / 2))
        x = max(0, min(target_w - patch_size, x))
        y = max(0, min(target_h - patch_size, y))
        patch = extract_patch(gray, M, x, y, patch_size)
        valid = extract_patch(source_valid, M, x, y, patch_size, nearest=True)
        coverage = float(np.mean(valid > 0.5))
        if coverage < 0.70:
            continue
        ph = phase_from_patch(patch, valid)
        gx = int((ph["phase_x"] + x) % SYNC_CELL)
        gy = int((ph["phase_y"] + y) % SYNC_CELL)
        records.append({"z": ph["z"], "gx": gx, "gy": gy, "coverage": coverage})
        if len(records) >= max_patches:
            break

    if not records:
        return None

    best_support = []
    best_score = -1e9
    for anchor in records:
        support = [
            r for r in records
            if _circular_distance(r["gx"], anchor["gx"]) <= 10
            and _circular_distance(r["gy"], anchor["gy"]) <= 10
        ]
        zs = [r["z"] for r in support]
        score = float(np.median(zs) + 0.45 * (len(support) - 1))
        if len(support) == 1 and len(records) >= 2:
            score -= 0.75
        if score > best_score:
            best_score = score
            best_support = support

    anchor_x = best_support[0]["gx"]
    anchor_y = best_support[0]["gy"]

    def circular_median(values, anchor):
        unwrapped = []
        for v in values:
            delta = ((v - anchor + SYNC_CELL / 2) % SYNC_CELL) - SYNC_CELL / 2
            unwrapped.append(anchor + delta)
        return int(round(float(np.median(unwrapped)))) % SYNC_CELL

    phase_x = circular_median([r["gx"] for r in best_support], anchor_x)
    phase_y = circular_median([r["gy"] for r in best_support], anchor_y)

    return {
        "score": float(best_score),
        "support": len(best_support),
        "phase_x": phase_x,
        "phase_y": phase_y,
        "target_w": target_w,
        "target_h": target_h,
        "records": records,
        "M": M,
    }


def find_geometry_candidates(
    img,
    min_scale=0.25,
    max_scale=2.5,
    analysis_max=3072,
    peak_limit=400,
    output_candidates=96,
):
    gray = image_gray(img)
    H, W = gray.shape
    d = min(1.0, float(analysis_max) / float(max(H, W)))
    if d < 1.0:
        small = cv2.resize(gray, (max(128, int(round(W * d))), max(128, int(round(H * d)))), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    sigma = max(0.8, 1.2 * d)
    residual = small - cv2.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma)
    ah, aw = residual.shape
    window = np.hanning(ah).astype(np.float32)[:, None] * np.hanning(aw).astype(np.float32)[None, :]
    F = np.fft.fft2(residual * window)
    corr = np.fft.fftshift(np.fft.ifft2(np.abs(F) ** 2).real).astype(np.float32)
    background = cv2.GaussianBlur(corr, (0, 0), sigmaX=max(3.0, 8.0 * d), sigmaY=max(3.0, 8.0 * d))
    prominence = corr - background

    cy, cx = ah // 2, aw // 2
    yy, xx = np.mgrid[:ah, :aw]
    dx = xx - cx
    dy = yy - cy
    radius = np.sqrt(dx * dx + dy * dy)
    low = max(8.0, SYNC_CELL * min_scale * d * 0.65)
    high = min(min(ah, aw) * 0.48, SYNC_CELL * max_scale * d * 1.35)
    band = (radius >= low) & (radius <= high)
    dilated = cv2.dilate(prominence, np.ones((5, 5), dtype=np.uint8))
    ys, xs = np.nonzero((prominence >= dilated - 1e-8) & band)
    if len(xs) == 0:
        return []
    scores = prominence[ys, xs]
    order = np.argsort(scores)[::-1][: int(peak_limit)]

    def sample(vx, vy, r=2):
        x = int(round(cx + vx))
        y = int(round(cy + vy))
        if x - r < 0 or y - r < 0 or x + r >= aw or y + r >= ah:
            return -10.0
        return float(np.max(prominence[y-r:y+r+1, x-r:x+r+1]))

    raw = []
    for idx in order:
        vx = float(xs[idx] - cx)
        vy = float(ys[idx] - cy)
        if vx < 0 or (abs(vx) < 1e-9 and vy < 0):
            continue
        length = math.hypot(vx, vy)
        scale = length / (SYNC_CELL * d)
        if not (min_scale <= scale <= max_scale):
            continue
        sv = float(scores[idx])
        ux, uy = -vy, vx
        su = sample(ux, uy)
        diag1 = sample(vx + ux, vy + uy)
        diag2 = sample(vx - ux, vy - uy)
        proposal = sv + 0.55 * su + 0.15 * (diag1 + diag2)
        base_angle = math.degrees(math.atan2(vy, vx))

        # Square-lattice autocorrelation is 90-degree ambiguous. Emit all
        # quarter-turn orientations; the asymmetric PN tile phase resolves it.
        for k in range(4):
            angle = ((base_angle + 90.0 * k + 180.0) % 360.0) - 180.0
            theta = math.radians(angle)
            c, s = math.cos(theta), math.sin(theta)
            A = scale * np.asarray([[c, -s], [s, c]], dtype=np.float64)
            raw.append({
                "proposal": float(proposal),
                "scale": float(scale),
                "angle_deg": float(angle),
                "A": A,
                "peak": float(sv),
                "perp": float(su),
            })

    raw.sort(key=lambda r: r["proposal"], reverse=True)
    selected = []
    for cand in raw:
        duplicate = False
        for prior in selected:
            ds = abs(math.log(cand["scale"] / prior["scale"]))
            da = abs(((cand["angle_deg"] - prior["angle_deg"] + 180.0) % 360.0) - 180.0)
            if ds < 0.018 and da < 2.0:
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(cand)
        if len(selected) >= int(output_candidates):
            break

    return selected


