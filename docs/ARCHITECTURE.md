# Architecture

The system combines several layers rather than relying on a single watermark detector:

1. **Payload framing**: up to 19 ASCII bytes are padded and encoded with 13 Reed-Solomon parity bytes, producing exactly 32 bytes / 256 bits.
2. **Repeated learned payload**: the same 256-bit payload is embedded independently into non-overlapping 1024×1024 image cells using PixelSeal.
3. **Synchronization layer**: a low-amplitude, image-adaptive periodic reference is added across the image. The decoder uses its spatial autocorrelation and local phase to propose rotation/scale/translation alignment without requiring the original dimensions or EXIF.
4. **Multi-copy validation**: surviving payload cells are sampled under the candidate geometry. Multiple raw logit aggregation strategies are tried.
5. **ECC gate**: a geometry candidate is accepted only when the reconstructed 256 bits form a valid Reed-Solomon codeword and ASCII payload.

## Why repeated cells?

A single global payload can lose too much spatial evidence after a crop. Independent repeated cells allow a decoder to recover from a surviving subset of the image.

## Why ECC?

PixelSeal returns soft bit logits. Reed-Solomon parity converts approximate bit recovery into an exact payload when the byte-symbol error count is within the code's correction capability.

## Limitations

- Very small surviving crops may contain insufficient watermark evidence.
- Severe projective/nonlinear warps are not guaranteed.
- Robustness depends on image content, output compression, watermark strengths, and the sequence of edits.
- Synchronization proposals can occur on unwatermarked natural images; payload detection plus ECC is the final acceptance gate.
- This is not a cryptographic authentication system.
