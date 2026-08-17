# Development history

The current design was reached through a sequence of failure-driven iterations. This document records the major architectural changes without preserving private test filenames or payloads.

| Stage | Change | Outcome |
|---|---|---|
| Whole-image payload | Embedded one 256-bit learned watermark over the image. | Strong baseline, but cropping removed too much evidence. |
| JPEG/ICC handling | Saved high-quality JPEG with 4:4:4 chroma and preserved ICC profiles. | Practical output size without unintended global color shifts. |
| Reed-Solomon ECC | Reframed the payload as 19 data bytes + 13 parity bytes = 256 bits. | Exact payload recovery became possible despite a limited number of symbol errors. |
| Overlapping spatial spread | Tried many overlapping learned-watermark regions and averaged residuals. | Rejected: overlapping residuals interfered and could fail even without attacks. |
| Independent repeated cells | Repeated the same payload in non-overlapping 1024×1024 cells. | Large improvement under cropping and local damage. |
| Phase-independent windows | Added partial-cell searches to tolerate arbitrary crop offsets. | Recovered from unknown tile phase. |
| Auxiliary learned synchronization | Added an external geometric synchronization layer. | Helped many rotation/crop cases but could occasionally produce a bad geometric rectification. |
| Multi-copy logit voting | Combined raw detector logits from multiple surviving cells. | Improved JPEG and local-edit robustness. |
| Blind resize experiments | Tried to infer resize scale from payload-detector consistency. | Rejected: detector confidence/consensus can be high at the wrong scale. |
| Periodic payload estimator | Tried to infer geometry from repeated payload responses. | Rejected: learned payload outputs were not a sufficiently reliable geometry signal. |
| Known-size diagnostic | Supplied original dimensions only as a debugging experiment. | Proved the payload remained recoverable when scale was correct, but external size information was not acceptable for blind decoding. |
| Sparse frequency pilot | Added a weak frequency-domain reference for blind scale estimation. | Worked on some resize/JPEG cases, but sparse spectral peaks became ambiguous after severe crop/rotation. |
| Adaptive visual masking | Reduced synchronization strength in dark/smooth regions and preserved more energy in textured regions. | Better invisibility at useful synchronization strength. |
| Candidate scale validation | Treated sync estimates as proposals and used payload+ECC as the final validator. | More reliable than trusting the highest synchronization score. |
| Direct self-synchronization | Moved geometry estimation ahead of unreliable external rectification. | Removed dependency on original camera dimensions/EXIF. |
| Dense repeated synchronization | Replaced the sparse pilot with the current repeated, image-adaptive synchronization reference. | Much better crop survival and clearer spatial autocorrelation. |
| Raw fast path | Decode nominal payload cells before any geometry work. | Untouched/already-aligned images decode quickly. |
| Bounded geometry validation | Geometry proposals receive a fixed payload-probe budget; ECC is the acceptance gate. | Prevents combinatorial runaway on false geometry candidates. |
| Public cleanup | Removed legacy-script imports, plaintext-message sidecars, private filenames, and checkpoint redistribution. | Standalone GitHub-ready release candidate. |
