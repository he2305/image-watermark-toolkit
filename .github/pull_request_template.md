## Summary

## Testing

- [ ] `python -m compileall -q src encode_watermark.py decode_watermark.py scripts`
- [ ] `pytest -q`
- [ ] Positive watermark test performed if algorithm behavior changed
- [ ] Unwatermarked negative-control test performed if decoder behavior changed
- [ ] No model checkpoints, private images, or private payloads added
