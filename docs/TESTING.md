# Robustness testing

Watermark robustness should be reported as an attack matrix rather than a single "works / does not work" claim.

For each test image, retain an untouched source privately and record transformations applied to a separate watermarked copy.

Suggested dimensions:

| Category | Examples |
|---|---|
| Baseline | untouched watermarked JPEG/PNG |
| JPEG | Q90, Q70, Q50, aggressive size reduction |
| Resize | 0.75×, 0.5×, 1.25× |
| Rotation | ±5°, ±15°, ±30°, 90° |
| Crop | 90%, 50%, ~1/3 surviving area |
| Combined | rotation + crop + resize + JPEG |
| Local edits | small masks, blur, retouching |
| Negative control | original unwatermarked image |

Record at minimum:

- input dimensions after attack;
- file size / JPEG quality when known;
- exact recovered text or failure;
- decode runtime;
- whether recovery used the raw fast path or geometry recovery.

Do not publish private test photographs merely to demonstrate a result. A reproducible public test corpus can be added separately under a compatible license.
